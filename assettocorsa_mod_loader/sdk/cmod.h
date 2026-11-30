// cmod SDK - include this in your mod DLL.
//
// A mod is a 64-bit DLL dropped into <Assetto Corsa>/cmods/. It is loaded automatically,
// and reloaded when the file changes. Exports (all optional):
//   CMOD_EXPORT bool CModInit(const CModAPI* api);   // return false to abort load
//   CMOD_EXPORT void CModTick();                     // every frame, on the render thread
//   CMOD_EXPORT void CModDrawUI(bool menuOpen);      // every frame, inside an ImGui frame
//                                                    // (include cmod_imgui.h, call CModImGuiAttach first)
//   CMOD_EXPORT void CModShutdown();                 // before unload / reload
#pragma once
#include <cstddef>

#define CMOD_API_VERSION 2
#define CMOD_EXPORT extern "C" __declspec(dllexport)

enum CModLogLevel { CMOD_INFO = 0, CMOD_WARN = 1, CMOD_ERROR = 2 };

struct CModAPI {
    int version;
    const char* modName;  // this mod's file name
    // printf-style logging into the loader's ImGui window and cmods/loader.log
    void (*Log)(const char* modName, CModLogLevel level, const char* fmt, ...);
    void* gameBase;       // base address of acs.exe in memory

    // --- ImGui sharing (see cmod_imgui.h) ---
    void* (*GetImGuiContext)();                 // null until the overlay is up
    int imguiVersionNum;                        // IMGUI_VERSION_NUM the loader was built with
    void* (*imguiAlloc)(size_t size, void* user);
    void  (*imguiFree)(void* ptr, void* user);
    void* imguiAllocUser;

    bool (*IsMenuOpen)(); // is the loader window open (INSERT)?
};
