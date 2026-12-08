#include "slic3r/Utils/Elegoo/SlicerIPC.hpp"
#include "slic3r/Utils/Elegoo/IPCCommon.hpp"
#include "slic3r/GUI/GUI_App.hpp"
#include "slic3r/GUI/MainFrame.hpp"
#include "slic3r/GUI/NotificationManager.hpp"
#include "slic3r/GUI/PartPlate.hpp"
#include "slic3r/GUI/Plater.hpp"
#include "slic3r/GUI/Selection.hpp"
#include "slic3r/GUI/GLCanvas3D.hpp"
#include "libslic3r/AppConfig.hpp"
#include "libslic3r/Config.hpp"
#include "libslic3r/Format/bbs_3mf.hpp"
#include "libslic3r/GCode/GCodeProcessor.hpp"
#include "libslic3r/GCode/ThumbnailData.hpp"
#include "libslic3r/GCode/Thumbnails.hpp"
#include "libslic3r/Geometry.hpp"
#include "libslic3r/Model.hpp"
#include "libslic3r/PresetBundle.hpp"
#include "libslic3r/PrinterNetworkInfo.hpp"

#include <wx/utils.h>
#include <boost/filesystem.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <future>
#include <string>
#include <vector>

namespace Slic3r {

namespace {

constexpr double PI_VAL = 3.14159265358979323846;

inline double deg2rad(double deg) { return deg * (PI_VAL / 180.0); }
inline double rad2deg(double rad) { return rad * (180.0 / PI_VAL); }

std::string base64_encode(const unsigned char *data, size_t len)
{
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t a = data[i];
        const uint32_t b = (i + 1 < len) ? data[i + 1] : 0;
        const uint32_t c = (i + 2 < len) ? data[i + 2] : 0;
        const uint32_t triple = (a << 16) | (b << 8) | c;
        out.push_back(kTable[(triple >> 18) & 0x3F]);
        out.push_back(kTable[(triple >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kTable[(triple >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kTable[triple & 0x3F] : '=');
    }
    return out;
}

void maybe_notify_ui(GUI::Plater *plater, const nlohmann::json &params, const std::string &msg)
{
    if (!plater || !params.value("notify_ui", false) || msg.empty())
        return;
    if (auto *nm = plater->get_notification_manager())
        nm->push_notification("[MCP] " + msg);
}

nlohmann::json serialize_object_info(const ModelObject *obj, size_t idx)
{
    nlohmann::json j;
    j["index"] = idx;
    j["id"]    = obj->id().id;
    j["name"]  = obj->name;

    std::string extruder_val = "0";
    if (const auto *opt = obj->config.option("extruder"))
        extruder_val = opt->serialize();
    j["extruder"] = extruder_val;

    const BoundingBoxf3 bbox = obj->raw_mesh_bounding_box();
    j["raw_size_mm"] = {bbox.size().x(), bbox.size().y(), bbox.size().z()};

    nlohmann::json instances_json = nlohmann::json::array();
    for (size_t i = 0; i < obj->instances.size(); ++i) {
        const ModelInstance *inst = obj->instances[i];
        const Vec3d off   = inst->get_offset();
        const Vec3d rot   = inst->get_rotation();
        const Vec3d scale = inst->get_scaling_factor();
        const Vec3d mir   = inst->get_mirror();
        const BoundingBoxf3 ibox = obj->instance_bounding_box(i);
        nlohmann::json ij;
        ij["index"]             = i;
        ij["offset_mm"]         = {off.x(), off.y(), off.z()};
        ij["bed_center_xy_mm"]  = {
            (ibox.min.x() + ibox.max.x()) * 0.5,
            (ibox.min.y() + ibox.max.y()) * 0.5
        };
        ij["rotation_deg"] = {rad2deg(rot.x()), rad2deg(rot.y()), rad2deg(rot.z())};
        ij["scale"]        = {scale.x(), scale.y(), scale.z()};
        ij["mirror"]       = {mir.x(), mir.y(), mir.z()};
        ij["printable"]    = inst->printable;
        instances_json.push_back(ij);
    }
    j["instances"] = instances_json;
    return j;
}

std::string get_config_option_serialized(const DynamicPrintConfig &cfg, const std::string &key)
{
    if (const ConfigOption *opt = cfg.option(key))
        return opt->serialize();
    return "";
}

Vec2d get_bed_center_xy(const PresetBundle *presets)
{
    if (presets) {
        if (const auto *area = presets->project_config.option<ConfigOptionPoints>("printable_area")) {
            if (!area->values.empty()) {
                BoundingBoxf bb(area->values);
                return bb.center();
            }
        }
    }
    return Vec2d(128.0, 128.0);
}

IPCResponse handle_on_ui_thread(const IPCRequest &request)
{
    IPCResponse resp;
    resp.id     = request.id;
    resp.method = request.method;
    resp.code   = static_cast<int>(PrinterNetworkErrorCode::SUCCESS);

    const std::string dot = "slicer.";
    const std::string action =
        (request.method.rfind(dot, 0) == 0) ? request.method.substr(dot.size()) : request.method;

    GUI::GUI_App &app = GUI::wxGetApp();
    GUI::Plater *plater = app.plater();
    if (!plater) {
        resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
        resp.message = "Plater is not initialized";
        return resp;
    }

    PresetBundle *presets = app.preset_bundle;
    const auto   &params  = request.params.is_object() ? request.params : nlohmann::json::object();

    if (action == "ping") {
        resp.data = {
            {"ok", true},
            {"objects_count", plater->model().objects.size()},
            {"has_presets", presets != nullptr},
            {"plates_count", plater->get_partplate_list().get_plate_count()}
        };
        return resp;
    }

    if (action == "notify") {
        const std::string msg = params.value("message", "");
        if (msg.empty()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Missing 'message' parameter";
            return resp;
        }
        bool pushed = false;
        if (auto *nm = plater->get_notification_manager()) {
            nm->push_notification("[MCP] " + msg);
            pushed = true;
        }
        resp.data = {{"ok", pushed}, {"message", msg}};
        return resp;
    }

    if (action == "getState") {
        nlohmann::json objs = nlohmann::json::array();
        for (size_t i = 0; i < plater->model().objects.size(); ++i)
            objs.push_back(serialize_object_info(plater->model().objects[i], i));

        nlohmann::json filaments = nlohmann::json::array();
        if (presets) {
            const auto colors = presets->project_config.option("filament_colour")
                ? presets->project_config.option("filament_colour")->serialize()
                : "";
            for (size_t i = 0; i < presets->filament_presets.size(); ++i) {
                filaments.push_back({
                    {"slot", i + 1},
                    {"preset", presets->filament_presets[i]}
                });
            }
            resp.data["filament_colours"] = colors;
            resp.data["print_preset"]     = presets->prints.get_selected_preset_name();
            resp.data["printer_preset"]   = presets->printers.get_selected_preset_name();
        }
        auto &ppl = plater->get_partplate_list();
        resp.data["objects"]             = objs;
        resp.data["filaments"]           = filaments;
        resp.data["current_plate_index"] = ppl.get_curr_plate_index();
        resp.data["plates_count"]        = ppl.get_plate_count();
        resp.data["can_undo"]            = plater->can_undo();
        resp.data["can_redo"]            = plater->can_redo();
        return resp;
    }

    if (action == "newProject") {
        const std::string name = params.value("name", "");
        plater->new_project(true, true, wxString::FromUTF8(name));
        maybe_notify_ui(plater, params, "New project created");
        resp.data = {{"ok", true}};
        return resp;
    }

    if (action == "openProject") {
        const std::string path = params.value("path", "");
        if (path.empty() || !boost::filesystem::exists(path)) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Project file not found: " + path;
            return resp;
        }
        const bool suppress = params.value("suppress_warnings", true);
        std::string prev_no_warn;
        bool had_app_cfg = false;
        if (suppress && app.app_config) {
            had_app_cfg  = true;
            prev_no_warn = app.app_config->get("no_warn_when_modified_gcodes");
            app.app_config->set("no_warn_when_modified_gcodes", "true");
        }
        plater->load_project(wxString::FromUTF8(path));
        if (had_app_cfg && prev_no_warn != "true") {
            app.app_config->set("no_warn_when_modified_gcodes", prev_no_warn);
        }
        maybe_notify_ui(plater, params, "Project synced to GUI");
        resp.data = {{"ok", true}, {"path", path}, {"objects_count", plater->model().objects.size()}};
        return resp;
    }

    if (action == "saveProject" || action == "export3mf") {
        const std::string path = params.value("path", "");
        if (path.empty()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Missing 'path' parameter";
            return resp;
        }
        const int plate_idx = params.value("plate_index", -1);
        const int rc        = plater->export_3mf(boost::filesystem::path(path), SaveStrategy::Default, plate_idx);
        resp.data = {{"ok", rc == 0}, {"return_code", rc}, {"path", path}};
        return resp;
    }

    if (action == "addObject") {
        std::vector<std::string> paths;
        if (params.contains("paths") && params["paths"].is_array()) {
            for (const auto &p : params["paths"])
                if (p.is_string())
                    paths.push_back(p.get<std::string>());
        } else if (params.contains("path") && params["path"].is_string()) {
            paths.push_back(params["path"].get<std::string>());
        }
        if (paths.empty()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Missing 'path' or 'paths'";
            return resp;
        }
        const auto loaded = plater->load_files(paths, LoadStrategy::LoadModel, false);
        maybe_notify_ui(plater, params, "Added object(s) to plate");
        resp.data = {
            {"ok", !loaded.empty()},
            {"loaded_indices", loaded},
            {"objects_count", plater->model().objects.size()}
        };
        return resp;
    }

    if (action == "removeObject") {
        if (params.value("all", false)) {
            plater->delete_all_objects_from_model();
            resp.data = {{"ok", true}, {"objects_count", plater->model().objects.size()}};
            return resp;
        }
        const int idx = params.value("object_index", -1);
        if (idx < 0 || static_cast<size_t>(idx) >= plater->model().objects.size()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid object_index";
            return resp;
        }
        const bool ok = plater->delete_object_from_model(static_cast<size_t>(idx), true);
        resp.data = {{"ok", ok}, {"objects_count", plater->model().objects.size()}};
        return resp;
    }

    if (action == "listObjects") {
        nlohmann::json objs = nlohmann::json::array();
        for (size_t i = 0; i < plater->model().objects.size(); ++i)
            objs.push_back(serialize_object_info(plater->model().objects[i], i));
        resp.data = {{"objects", objs}};
        return resp;
    }

    if (action == "rotateObject" || action == "transformObject" || action == "moveObject") {
        const int obj_idx  = params.value("object_index", -1);
        const int inst_idx = params.value("instance_index", 0);
        if (obj_idx < 0 || static_cast<size_t>(obj_idx) >= plater->model().objects.size()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid object_index";
            return resp;
        }
        ModelObject *obj = plater->model().objects[obj_idx];
        if (inst_idx < 0 || static_cast<size_t>(inst_idx) >= obj->instances.size()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid instance_index";
            return resp;
        }
        ModelInstance *inst = obj->instances[inst_idx];
        const bool relative = params.value("relative", false);

        if (params.contains("rotation_deg") && params["rotation_deg"].is_array() && params["rotation_deg"].size() == 3) {
            Vec3d r(deg2rad(params["rotation_deg"][0].get<double>()),
                    deg2rad(params["rotation_deg"][1].get<double>()),
                    deg2rad(params["rotation_deg"][2].get<double>()));
            if (relative)
                r += inst->get_rotation();
            inst->set_rotation(r);
        }
        if (params.contains("scale") && params["scale"].is_array() && params["scale"].size() == 3) {
            Vec3d s(params["scale"][0].get<double>(),
                    params["scale"][1].get<double>(),
                    params["scale"][2].get<double>());
            inst->set_scaling_factor(s);
        } else if (params.contains("scale") && params["scale"].is_number()) {
            const double s = params["scale"].get<double>();
            inst->set_scaling_factor(Vec3d(s, s, s));
        }
        if (params.contains("mirror") && params["mirror"].is_array() && params["mirror"].size() == 3) {
            Vec3d m(params["mirror"][0].get<double>(),
                    params["mirror"][1].get<double>(),
                    params["mirror"][2].get<double>());
            inst->set_mirror(m);
        }
        if (params.contains("offset_mm") && params["offset_mm"].is_array() && params["offset_mm"].size() == 3) {
            Vec3d o(params["offset_mm"][0].get<double>(),
                    params["offset_mm"][1].get<double>(),
                    params["offset_mm"][2].get<double>());
            if (relative)
                o += inst->get_offset();
            inst->set_offset(o);
        }

        // Ergonomic bed-center positioning (`position_mm`, `delta_mm`, `center_on_bed`)
        if (params.value("center_on_bed", false)) {
            obj->invalidate_bounding_box();
            const BoundingBoxf3 ibox = obj->instance_bounding_box(static_cast<size_t>(inst_idx));
            const Vec2d cur_center((ibox.min.x() + ibox.max.x()) * 0.5, (ibox.min.y() + ibox.max.y()) * 0.5);
            const Vec2d bed_center = get_bed_center_xy(presets);
            Vec3d off = inst->get_offset();
            off.x() += (bed_center.x() - cur_center.x());
            off.y() += (bed_center.y() - cur_center.y());
            inst->set_offset(off);
        } else if (params.contains("position_mm") && params["position_mm"].is_array() && params["position_mm"].size() >= 2) {
            obj->invalidate_bounding_box();
            const BoundingBoxf3 ibox = obj->instance_bounding_box(static_cast<size_t>(inst_idx));
            const double cur_cx = (ibox.min.x() + ibox.max.x()) * 0.5;
            const double cur_cy = (ibox.min.y() + ibox.max.y()) * 0.5;
            Vec3d off = inst->get_offset();
            off.x() += (params["position_mm"][0].get<double>() - cur_cx);
            off.y() += (params["position_mm"][1].get<double>() - cur_cy);
            if (params["position_mm"].size() >= 3)
                off.z() += (params["position_mm"][2].get<double>() - ibox.min.z());
            inst->set_offset(off);
        } else if (params.contains("delta_mm") && params["delta_mm"].is_array() && params["delta_mm"].size() >= 2) {
            Vec3d off = inst->get_offset();
            off.x() += params["delta_mm"][0].get<double>();
            off.y() += params["delta_mm"][1].get<double>();
            if (params["delta_mm"].size() >= 3)
                off.z() += params["delta_mm"][2].get<double>();
            inst->set_offset(off);
        }

        if (params.value("ensure_on_bed", true))
            obj->ensure_on_bed();
        plater->changed_object(*obj);
        maybe_notify_ui(plater, params, "Updated object transform: " + obj->name);
        resp.data = {{"ok", true}, {"object", serialize_object_info(obj, static_cast<size_t>(obj_idx))}};
        return resp;
    }

    if (action == "layOnFace") {
        const int obj_idx = params.value("object_index", -1);
        if (obj_idx < 0 || static_cast<size_t>(obj_idx) >= plater->model().objects.size()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid object_index";
            return resp;
        }
        if (!params.contains("normal") || !params["normal"].is_array() || params["normal"].size() != 3) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Missing normal [nx, ny, nz]";
            return resp;
        }
        ModelObject *obj = plater->model().objects[obj_idx];
        const int inst_idx = params.value("instance_index", 0);
        if (inst_idx < 0 || static_cast<size_t>(inst_idx) >= obj->instances.size()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid instance_index";
            return resp;
        }
        Vec3d n(params["normal"][0].get<double>(),
                params["normal"][1].get<double>(),
                params["normal"][2].get<double>());
        if (n.norm() < 1e-9) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Normal vector cannot be zero";
            return resp;
        }
        n.normalize();
        const Eigen::Quaterniond q = Eigen::Quaterniond::FromTwoVectors(n, Vec3d(0.0, 0.0, -1.0));
        obj->instances[inst_idx]->rotate(q.toRotationMatrix());
        obj->ensure_on_bed();
        plater->changed_object(*obj);
        resp.data = {{"ok", true}, {"object", serialize_object_info(obj, static_cast<size_t>(obj_idx))}};
        return resp;
    }

    if (action == "arrangeObjects") {
        plater->arrange();
        maybe_notify_ui(plater, params, "Arranged objects on bed");
        resp.data = {{"ok", true}};
        return resp;
    }

    if (action == "autoOrientObject") {
        plater->orient();
        maybe_notify_ui(plater, params, "Auto-oriented objects");
        resp.data = {{"ok", true}};
        return resp;
    }

    if (action == "getFilaments") {
        nlohmann::json slots = nlohmann::json::array();
        if (presets) {
            for (size_t i = 0; i < presets->filament_presets.size(); ++i) {
                slots.push_back({{"slot", i + 1}, {"preset", presets->filament_presets[i]}});
            }
            resp.data = {
                {"slots", slots},
                {"filament_colour", get_config_option_serialized(presets->project_config, "filament_colour")},
                {"filament_type", presets->filaments.get_edited_preset().config.option("filament_type")
                    ? presets->filaments.get_edited_preset().config.option("filament_type")->serialize() : ""}
            };
        }
        return resp;
    }

    if (action == "addFilament") {
        plater->add_filament();
        resp.data = {{"ok", true}, {"count", presets ? presets->filament_presets.size() : 0}};
        return resp;
    }

    if (action == "removeFilament") {
        const int slot = params.value("slot", 0);
        if (slot >= 1)
            plater->delete_filament(static_cast<size_t>(slot - 1));
        else
            plater->delete_filament();
        resp.data = {{"ok", true}, {"count", presets ? presets->filament_presets.size() : 0}};
        return resp;
    }

    if (action == "setFilament") {
        if (!presets) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            resp.message = "PresetBundle unavailable";
            return resp;
        }
        const int slot = params.value("slot", 1);
        if (slot < 1) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "slot must be >= 1";
            return resp;
        }
        while (presets->filament_presets.size() < static_cast<size_t>(slot))
            plater->add_filament();

        if (params.contains("preset") && params["preset"].is_string()) {
            presets->set_filament_preset(static_cast<size_t>(slot - 1), params["preset"].get<std::string>());
        }
        if (params.contains("color") && params["color"].is_string()) {
            if (auto *opt = presets->project_config.opt<ConfigOptionStrings>("filament_colour", true)) {
                while (opt->values.size() < presets->filament_presets.size())
                    opt->values.push_back("#FFFFFF");
                opt->values[static_cast<size_t>(slot - 1)] = params["color"].get<std::string>();
            }
        }
        app.load_current_presets(false, true);
        plater->update();
        maybe_notify_ui(plater, params, "Updated filament slot " + std::to_string(slot));
        resp.data = {{"ok", true}, {"slot", slot}, {"preset", presets->filament_presets[slot - 1]}};
        return resp;
    }

    if (action == "assignObjectFilament") {
        const int obj_idx = params.value("object_index", -1);
        const int slot    = params.value("slot", 1);
        if (obj_idx < 0 || static_cast<size_t>(obj_idx) >= plater->model().objects.size() || slot < 1) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid object_index or slot";
            return resp;
        }
        ModelObject *obj = plater->model().objects[obj_idx];
        obj->config.set_key_value("extruder", new ConfigOptionInt(slot));
        plater->changed_object(*obj);
        resp.data = {{"ok", true}, {"object_index", obj_idx}, {"slot", slot}};
        return resp;
    }

    if (action == "getObjectConfig") {
        const int obj_idx = params.value("object_index", 0);
        if (obj_idx < 0 || static_cast<size_t>(obj_idx) >= plater->model().objects.size()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid object_index";
            return resp;
        }
        const ModelObject *obj = plater->model().objects[obj_idx];
        nlohmann::json vals = nlohmann::json::object();
        for (const std::string &key : obj->config.keys()) {
            if (const ConfigOption *opt = obj->config.option(key))
                vals[key] = opt->serialize();
        }
        resp.data = {{"object_index", obj_idx}, {"values", vals}};
        return resp;
    }

    if (action == "setObjectConfig") {
        const int obj_idx = params.value("object_index", 0);
        if (obj_idx < 0 || static_cast<size_t>(obj_idx) >= plater->model().objects.size()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid object_index";
            return resp;
        }
        if (!params.contains("values") || !params["values"].is_object()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Missing 'values' object";
            return resp;
        }
        ModelObject *obj = plater->model().objects[obj_idx];
        ConfigSubstitutionContext subs{ ForwardCompatibilitySubstitutionRule::Enable };
        nlohmann::json applied = nlohmann::json::array();
        nlohmann::json failed  = nlohmann::json::array();
        for (auto it = params["values"].begin(); it != params["values"].end(); ++it) {
            std::string val_str = it.value().is_string()
                ? it.value().get<std::string>()
                : (it.value().is_boolean() ? (it.value().get<bool>() ? "1" : "0") : it.value().dump());
            if (obj->config.get().set_deserialize_nothrow(it.key(), val_str, subs, false))
                applied.push_back(it.key());
            else
                failed.push_back(it.key());
        }
        obj->config.touch();
        plater->changed_object(*obj);
        plater->update();
        maybe_notify_ui(plater, params, "Updated object parameters: " + obj->name);
        resp.data = {{"ok", failed.empty()}, {"object_index", obj_idx}, {"applied", applied}, {"failed", failed}};
        return resp;
    }

    if (action == "getConfig") {
        if (!presets) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            resp.message = "PresetBundle unavailable";
            return resp;
        }
        const std::string scope = params.value("scope", "print");
        const DynamicPrintConfig *target = &presets->prints.get_edited_preset().config;
        if (scope == "printer")
            target = &presets->printers.get_edited_preset().config;
        else if (scope == "filament")
            target = &presets->filaments.get_edited_preset().config;
        else if (scope == "project")
            target = &presets->project_config;

        nlohmann::json result = nlohmann::json::object();
        if (params.contains("keys") && params["keys"].is_array()) {
            for (const auto &k : params["keys"]) {
                if (k.is_string()) {
                    const std::string key = k.get<std::string>();
                    if (const ConfigOption *opt = target->option(key))
                        result[key] = opt->serialize();
                }
            }
        } else {
            for (const std::string &key : target->keys()) {
                if (const ConfigOption *opt = target->option(key))
                    result[key] = opt->serialize();
            }
        }
        resp.data = {{"scope", scope}, {"values", result}};
        return resp;
    }

    if (action == "setConfig") {
        if (!presets) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            resp.message = "PresetBundle unavailable";
            return resp;
        }
        const std::string scope = params.value("scope", "print");
        DynamicPrintConfig *target = &presets->prints.get_edited_preset().config;
        if (scope == "printer")
            target = &presets->printers.get_edited_preset().config;
        else if (scope == "filament")
            target = &presets->filaments.get_edited_preset().config;
        else if (scope == "project")
            target = &presets->project_config;

        if (!params.contains("values") || !params["values"].is_object()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Missing 'values' object";
            return resp;
        }

        ConfigSubstitutionContext subs{ ForwardCompatibilitySubstitutionRule::Enable };
        nlohmann::json applied = nlohmann::json::array();
        nlohmann::json failed  = nlohmann::json::array();

        for (auto it = params["values"].begin(); it != params["values"].end(); ++it) {
            const std::string key = it.key();
            std::string val_str;
            if (it.value().is_string())
                val_str = it.value().get<std::string>();
            else if (it.value().is_boolean())
                val_str = it.value().get<bool>() ? "1" : "0";
            else
                val_str = it.value().dump();

            if (target->set_deserialize_nothrow(key, val_str, subs, false))
                applied.push_back(key);
            else
                failed.push_back(key);
        }

        plater->on_config_change(*target);
        app.load_current_presets(false, true);
        plater->update();
        maybe_notify_ui(plater, params, "Updated " + std::to_string(applied.size()) + " setting(s)");
        resp.data = {{"ok", failed.empty()}, {"applied", applied}, {"failed", failed}};
        return resp;
    }

    if (action == "selectPreset") {
        if (!presets) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            resp.message = "PresetBundle unavailable";
            return resp;
        }
        const std::string kind = params.value("kind", "print");
        const std::string name = params.value("name", "");
        bool ok = false;
        if (kind == "print")
            ok = presets->prints.select_preset_by_name(name, true);
        else if (kind == "printer")
            ok = presets->printers.select_preset_by_name(name, true);
        else if (kind == "filament") {
            const int slot = params.value("slot", 1);
            presets->set_filament_preset(static_cast<size_t>(std::max(0, slot - 1)), name);
            ok = true;
        }
        app.load_current_presets(false, true);
        plater->update();
        maybe_notify_ui(plater, params, "Selected " + kind + " preset: " + name);
        resp.data = {{"ok", ok}, {"kind", kind}, {"name", name}};
        return resp;
    }

    if (action == "getPlates") {
        auto &ppl = plater->get_partplate_list();
        const int count = ppl.get_plate_count();
        nlohmann::json plates = nlohmann::json::array();
        for (int i = 0; i < count; ++i) {
            const PartPlate *plate = ppl.get_plate(i);
            if (!plate) continue;
            plates.push_back({
                {"index", i},
                {"plate_id", i + 1},
                {"name", plate->get_plate_name()},
                {"locked", plate->is_locked()},
                {"bed_type", static_cast<int>(plate->get_bed_type())}
            });
        }
        resp.data = {{"current_plate_index", ppl.get_curr_plate_index()}, {"plates", plates}};
        return resp;
    }

    if (action == "addPlate") {
        if (!plater->can_add_plate()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            resp.message = "Cannot add plate right now";
            return resp;
        }
        auto &ppl = plater->get_partplate_list();
        const int new_idx = ppl.create_plate(true);
        resp.data = {{"ok", new_idx >= 0}, {"plate_index", new_idx}, {"plates_count", ppl.get_plate_count()}};
        return resp;
    }

    if (action == "selectPlate") {
        int idx = params.value("plate_index", -1);
        if (idx < 0 && params.contains("plate_id"))
            idx = params["plate_id"].get<int>() - 1;
        if (idx < 0 || idx >= plater->get_partplate_list().get_plate_count()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::INVALID_PARAMETER);
            resp.message = "Invalid plate index";
            return resp;
        }
        const int rc = plater->select_plate(idx, false);
        resp.data = {{"ok", rc >= 0}, {"plate_index", idx}};
        return resp;
    }

    if (action == "deletePlate") {
        if (!plater->can_delete_plate()) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            resp.message = "Cannot delete last remaining plate";
            return resp;
        }
        int idx = params.value("plate_index", -1);
        const int rc = plater->delete_plate(idx);
        resp.data = {{"ok", rc >= 0}, {"plate_index", idx}, {"plates_count", plater->get_partplate_list().get_plate_count()}};
        return resp;
    }

    if (action == "undo") {
        if (!plater->can_undo()) {
            resp.data = {{"ok", false}, {"reason", "Nothing to undo"}, {"can_undo", false}, {"can_redo", plater->can_redo()}};
            return resp;
        }
        plater->undo();
        resp.data = {{"ok", true}, {"can_undo", plater->can_undo()}, {"can_redo", plater->can_redo()}};
        return resp;
    }

    if (action == "redo") {
        if (!plater->can_redo()) {
            resp.data = {{"ok", false}, {"reason", "Nothing to redo"}, {"can_undo", plater->can_undo()}, {"can_redo", false}};
            return resp;
        }
        plater->redo();
        resp.data = {{"ok", true}, {"can_undo", plater->can_undo()}, {"can_redo", plater->can_redo()}};
        return resp;
    }

    if (action == "getSliceInfo") {
        auto &ppl = plater->get_partplate_list();
        const int idx = params.value("plate_index", ppl.get_curr_plate_index());
        PartPlate *plate = (idx >= 0 && idx < ppl.get_plate_count()) ? ppl.get_plate(idx) : ppl.get_curr_plate();
        GCodeProcessorResult *sres = plate ? plate->get_slice_result() : nullptr;
        if (!sres) {
            resp.data = {{"valid", false}, {"plate_index", idx}};
            return resp;
        }
        const auto &stats = sres->print_statistics;
        const size_t normal_idx = static_cast<size_t>(PrintEstimatedStatistics::ETimeMode::Normal);
        const float est_time_s = normal_idx < stats.modes.size() ? stats.modes[normal_idx].time : 0.0f;
        nlohmann::json vol_by_ext = nlohmann::json::object();
        for (const auto &kv : stats.total_volumes_per_extruder)
            vol_by_ext[std::to_string(kv.first)] = kv.second;
        resp.data = {
            {"valid", true},
            {"plate_index", idx},
            {"estimated_time_s", est_time_s},
            {"total_filament_changes", stats.total_filament_changes},
            {"total_travel_distance_mm", stats.total_travel_distance},
            {"total_volumes_per_extruder_mm3", vol_by_ext}
        };
        return resp;
    }

    if (action == "screenshot") {
        GUI::GLCanvas3D *canvas = plater->canvas3D();
        if (!canvas) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            resp.message = "3D canvas unavailable";
            return resp;
        }
        const unsigned int w = static_cast<unsigned int>(std::clamp(params.value("width", 800), 64, 2048));
        const unsigned int h = static_cast<unsigned int>(std::clamp(params.value("height", 600), 64, 2048));
        ThumbnailData thumb;
        ThumbnailsParams tparams{ Vec2ds{Vec2d(w, h)}, true, true, true, false, 0, true };
        canvas->render_thumbnail(thumb, w, h, tparams, GUI::Camera::EType::Perspective, GUI::Camera::ViewAngleType::Iso);
        auto compressed = compress_thumbnail(thumb, GCodeThumbnailsFormat::PNG);
        if (!compressed || !compressed->data || compressed->size == 0) {
            resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            resp.message = "Failed to compress OpenGL screenshot";
            return resp;
        }
        const unsigned char *bytes = static_cast<const unsigned char *>(compressed->data);
        const std::string out_path = params.value("output_path", "");
        if (!out_path.empty()) {
            std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char *>(bytes), static_cast<std::streamsize>(compressed->size));
        }
        resp.data = {
            {"ok", true},
            {"width", thumb.width},
            {"height", thumb.height},
            {"base64_png", base64_encode(bytes, compressed->size)},
            {"output_path", out_path}
        };
        return resp;
    }

    if (action == "slice") {
        plater->reslice();
        resp.data = {{"ok", true}};
        return resp;
    }

    if (action == "exportGcode") {
        plater->export_gcode(false);
        resp.data = {{"ok", true}};
        return resp;
    }

    if (action == "exportGcode3mf") {
        const bool all_plates = params.value("all_plates", false);
        plater->export_gcode_3mf(all_plates);
        resp.data = {{"ok", true}};
        return resp;
    }

    resp.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_NOT_IMPLEMENTED);
    resp.message = "Unknown slicer IPC method: " + request.method;
    return resp;
}

} // namespace

IPCResponse SlicerIPC::handleRequest(const IPCRequest &request)
{
    if (wxIsMainThread()) {
        return handle_on_ui_thread(request);
    }

    auto promise = std::make_shared<std::promise<IPCResponse>>();
    std::future<IPCResponse> future = promise->get_future();

    GUI::wxGetApp().CallAfter([request, promise]() {
        try {
            promise->set_value(handle_on_ui_thread(request));
        } catch (const std::exception &e) {
            IPCResponse err;
            err.id      = request.id;
            err.method  = request.method;
            err.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            err.message = e.what();
            promise->set_value(err);
        } catch (...) {
            IPCResponse err;
            err.id      = request.id;
            err.method  = request.method;
            err.code    = static_cast<int>(PrinterNetworkErrorCode::OPERATION_FAILED);
            err.message = "Unknown exception inside SlicerIPC";
            promise->set_value(err);
        }
    });

    return future.get();
}

} // namespace Slic3r
