#pragma once
#include <windows.h>
#include <string>
#include <vector>
#include "cmod.h"

struct ModInfo {
    std::string name;
    bool loaded = false;
    bool failed = false;
    bool hasTick = false;
    void* base = nullptr;
    std::string error;
};

namespace ModManager {
    void Start(const std::wstring& modsDir);  // starts the folder watcher thread
    void Stop();                              // unloads everything
    void TickAll();                           // render thread, once per frame
    void DrawAll(bool menuOpen);              // inside the ImGui frame
    void Reload(const std::string& name);
    void Unload(const std::string& name);
    std::vector<ModInfo> Snapshot();
    const std::wstring& Dir();
}
