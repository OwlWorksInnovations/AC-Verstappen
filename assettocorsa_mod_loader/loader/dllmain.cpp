#include <windows.h>
#include <string>
#include "log.h"
#include "mod_manager.h"
#include "overlay.h"
#include "acrl_bridge.h"

static std::wstring GameDir() {
    wchar_t p[MAX_PATH]; GetModuleFileNameW(nullptr, p, MAX_PATH);
    std::wstring s = p;
    return s.substr(0, s.find_last_of(L"\\/"));
}

static DWORD WINAPI MainThread(LPVOID) {
    std::wstring mods = GameDir() + L"\\cmods";
    CreateDirectoryW(mods.c_str(), nullptr);
    Log::Init(mods + L"\\loader.log");
    LOGI("cmod loader started in PID %lu", GetCurrentProcessId());

    // Wait for the game to bring up D3D11
    for (int i = 0; i < 300 && !GetModuleHandleW(L"d3d11.dll"); i++) Sleep(100);
    if (!Overlay::Install()) LOGW("Overlay unavailable - mods will still load, but CModTick won't run");

    // cmods\acrl_bridge.off: skip the ACRL bridge. Its hooks patch acs.exe code (on top of CSP's own
    // hooks), which CSP reports as "INTEGRITY FAILURE".
    bool bridge = GetFileAttributesW((mods + L"\\acrl_bridge.off").c_str()) == INVALID_FILE_ATTRIBUTES;
    if (bridge) AcrlBridge::Install(); else LOGI("ACRL bridge disabled (cmods\\acrl_bridge.off)");
    ModManager::Start(mods);
    for (;;) { Sleep(1000); if (bridge) AcrlBridge::Heartbeat(); }
    return 0;
}

BOOL APIENTRY DllMain(HMODULE mod, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(mod);
        if (HANDLE t = CreateThread(nullptr, 0, MainThread, nullptr, 0, nullptr)) CloseHandle(t);
    }
    return TRUE;
}
