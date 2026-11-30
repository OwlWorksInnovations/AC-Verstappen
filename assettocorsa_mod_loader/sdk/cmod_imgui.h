// Lets a mod draw with the loader's ImGui context.
// Your mod must compile Dear ImGui v1.91.5 (same version as the loader: third_party/imgui).
//
//   CMOD_EXPORT void CModDrawUI(bool menuOpen) {
//       if (!CModImGuiAttach(g_api)) return;
//       ImGui::Begin("My mod"); ImGui::Text("hi"); ImGui::End();
//   }
#pragma once
#include "imgui.h"
#include "cmod.h"

inline bool CModImGuiAttach(const CModAPI* api) {
    if (!api || api->version < 2 || api->imguiVersionNum != IMGUI_VERSION_NUM) return false;
    void* ctx = api->GetImGuiContext();
    if (!ctx) return false;
    ImGui::SetAllocatorFunctions((ImGuiMemAllocFunc)api->imguiAlloc, (ImGuiMemFreeFunc)api->imguiFree, api->imguiAllocUser);
    ImGui::SetCurrentContext((ImGuiContext*)ctx);
    return true;
}
