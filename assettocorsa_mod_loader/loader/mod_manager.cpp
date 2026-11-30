// Watches <game>/cmods for *.dll files and loads them into the game process.
// Each mod is copied to cmods/.cache before loading so the original file is never
// locked: overwrite a mod while the game runs and it hot-reloads.
#include "mod_manager.h"
#include "log.h"
#include "overlay.h"
#include "imgui.h"
#include <atomic>
#include <thread>
#include <mutex>
#include <map>
#include <filesystem>

namespace fs = std::filesystem;

struct Mod {
    std::wstring path;
    std::string name;
    HMODULE handle = nullptr;
    FILETIME writeTime{};
    CModAPI api{};
    void (*tick)() = nullptr;
    void (*drawUI)(bool) = nullptr;
    void (*shutdown)() = nullptr;
    bool failed = false;
    std::string error;
};

static void* GetCtx() { return Overlay::Context(); }
static bool MenuOpen() { return Overlay::MenuOpen(); }

static std::wstring g_dir;
static std::recursive_mutex g_mtx;
static std::map<std::wstring, Mod> g_mods;  // key: lowercase file name
static std::atomic<bool> g_running{ false };
static std::thread g_thread;

static std::string ToUtf8(const std::wstring& w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(n - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), n, nullptr, nullptr);
    return s;
}

static void ModLog(const char* mod, CModLogLevel lv, const char* fmt, ...) {
    va_list a; va_start(a, fmt); Log::WriteV(mod, lv, fmt, a); va_end(a);
}

// SEH wrappers live in their own functions (no C++ objects with destructors allowed)
static bool SehCall(void (*f)()) {
    __try { f(); return true; } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}
static bool SehDraw(void (*f)(bool), bool menu) {
    __try { f(menu); return true; } __except (EXCEPTION_EXECUTE_HANDLER) { return false; }
}
static int SehInit(bool (*init)(const CModAPI*), const CModAPI* api) {
    __try { return init(api) ? 1 : 0; } __except (EXCEPTION_EXECUTE_HANDLER) { return -1; }
}

static void UnloadMod(Mod& m) {
    if (!m.handle) return;
    if (m.shutdown && !SehCall(m.shutdown)) LOGE("%s crashed in CModShutdown", m.name.c_str());
    FreeLibrary(m.handle);
    m.handle = nullptr; m.tick = nullptr; m.drawUI = nullptr; m.shutdown = nullptr;
    LOGI("Unloaded %s", m.name.c_str());
}

static void LoadMod(Mod& m) {
    m.failed = false; m.error.clear();

    fs::path cache = fs::path(g_dir) / L".cache";
    std::error_code ec;
    fs::create_directories(cache, ec);
    fs::path copy = cache / (std::to_wstring(GetTickCount64()) + L"_" + fs::path(m.path).filename().wstring());
    fs::copy_file(m.path, copy, fs::copy_options::overwrite_existing, ec);
    if (ec) { m.failed = true; m.error = "copy failed: " + ec.message(); LOGE("%s: %s", m.name.c_str(), m.error.c_str()); return; }

    m.handle = LoadLibraryW(copy.c_str());
    if (!m.handle) {
        m.failed = true; m.error = "LoadLibrary error " + std::to_string(GetLastError());
        LOGE("Failed to load %s (%s) - is it a 64-bit DLL?", m.name.c_str(), m.error.c_str());
        return;
    }

    auto init  = (bool(*)(const CModAPI*))GetProcAddress(m.handle, "CModInit");
    m.tick     = (void(*)())GetProcAddress(m.handle, "CModTick");
    m.shutdown = (void(*)())GetProcAddress(m.handle, "CModShutdown");
    m.drawUI   = (void(*)(bool))GetProcAddress(m.handle, "CModDrawUI");

    ImGuiMemAllocFunc af; ImGuiMemFreeFunc ff; void* ud;
    ImGui::GetAllocatorFunctions(&af, &ff, &ud);
    m.api = {};
    m.api.version = CMOD_API_VERSION;
    m.api.modName = m.name.c_str();
    m.api.Log = &ModLog;
    m.api.gameBase = GetModuleHandleW(nullptr);
    m.api.GetImGuiContext = &GetCtx;
    m.api.imguiVersionNum = IMGUI_VERSION_NUM;
    m.api.imguiAlloc = af; m.api.imguiFree = ff; m.api.imguiAllocUser = ud;
    m.api.IsMenuOpen = &MenuOpen;

    if (init) {
        int r = SehInit(init, &m.api);
        if (r != 1) {
            m.failed = true; m.error = r < 0 ? "crashed in CModInit" : "CModInit returned false";
            LOGE("%s: %s", m.name.c_str(), m.error.c_str());
            m.shutdown = nullptr; UnloadMod(m);
            return;
        }
    }
    LOGI("Loaded %s at %p%s", m.name.c_str(), m.handle, init ? "" : " (no CModInit export)");
}

static void Scan() {
    std::lock_guard lk(g_mtx);
    std::map<std::wstring, bool> seen;

    for (auto& e : fs::directory_iterator(g_dir, fs::directory_options::skip_permission_denied)) {
        if (!e.is_regular_file()) continue;
        if (_wcsicmp(e.path().extension().c_str(), L".dll") != 0) continue;

        std::wstring key = e.path().filename().wstring();
        CharLowerW(key.data());
        seen[key] = true;

        WIN32_FILE_ATTRIBUTE_DATA fad;
        if (!GetFileAttributesExW(e.path().c_str(), GetFileExInfoStandard, &fad)) continue;

        auto it = g_mods.find(key);
        if (it == g_mods.end()) {
            Mod& m = g_mods[key];
            m.path = e.path().wstring(); m.name = ToUtf8(e.path().filename().wstring());
            m.writeTime = fad.ftLastWriteTime;
            LOGI("Found new mod: %s", m.name.c_str());
            LoadMod(m);
        } else if (CompareFileTime(&it->second.writeTime, &fad.ftLastWriteTime) != 0) {
            it->second.writeTime = fad.ftLastWriteTime;
            LOGI("Mod changed on disk, reloading: %s", it->second.name.c_str());
            Sleep(250); // let the writer finish
            UnloadMod(it->second);
            LoadMod(it->second);
        }
    }

    for (auto it = g_mods.begin(); it != g_mods.end();) {
        if (!seen.count(it->first)) {
            LOGI("Mod removed: %s", it->second.name.c_str());
            UnloadMod(it->second);
            it = g_mods.erase(it);
        } else ++it;
    }
}

void ModManager::Start(const std::wstring& dir) {
    g_dir = dir;
    std::error_code ec;
    fs::create_directories(dir, ec);
    fs::remove_all(fs::path(dir) / L".cache", ec);  // old copies from last session
    g_running = true;
    g_thread = std::thread([] {
        while (g_running) {
            try { Scan(); } catch (const std::exception& e) { LOGE("Scan error: %s", e.what()); }
            for (int i = 0; i < 10 && g_running; i++) Sleep(100);
        }
    });
}

void ModManager::Stop() {
    g_running = false;
    if (g_thread.joinable()) g_thread.join();
    std::lock_guard lk(g_mtx);
    for (auto& [k, m] : g_mods) UnloadMod(m);
    g_mods.clear();
}

void ModManager::TickAll() {
    std::unique_lock lk(g_mtx, std::try_to_lock);
    if (!lk.owns_lock()) return; // scanner busy, skip this frame
    for (auto& [k, m] : g_mods) {
        if (m.tick && !SehCall(m.tick)) {
            m.tick = nullptr; m.failed = true; m.error = "crashed in CModTick (tick disabled)";
            LOGE("%s: %s", m.name.c_str(), m.error.c_str());
        }
    }
}

void ModManager::DrawAll(bool menuOpen) {
    std::unique_lock lk(g_mtx, std::try_to_lock);
    if (!lk.owns_lock()) return;
    for (auto& [k, m] : g_mods) {
        if (m.drawUI && !SehDraw(m.drawUI, menuOpen)) {
            m.drawUI = nullptr; m.failed = true; m.error = "crashed in CModDrawUI (UI disabled)";
            LOGE("%s: %s", m.name.c_str(), m.error.c_str());
        }
    }
}

static Mod* Find(const std::string& name) {
    for (auto& [k, m] : g_mods) if (m.name == name) return &m;
    return nullptr;
}

void ModManager::Reload(const std::string& name) {
    std::lock_guard lk(g_mtx);
    if (auto m = Find(name)) { UnloadMod(*m); LoadMod(*m); }
}

void ModManager::Unload(const std::string& name) {
    std::lock_guard lk(g_mtx);
    if (auto m = Find(name)) UnloadMod(*m);
}

std::vector<ModInfo> ModManager::Snapshot() {
    std::lock_guard lk(g_mtx);
    std::vector<ModInfo> out;
    for (auto& [k, m] : g_mods)
        out.push_back({ m.name, m.handle != nullptr, m.failed, m.tick != nullptr, m.handle, m.error });
    return out;
}

const std::wstring& ModManager::Dir() { return g_dir; }
