#pragma once
namespace Overlay {
    bool Install();   // hooks IDXGISwapChain::Present / ResizeBuffers
    void Uninstall();
    void* Context();  // ImGuiContext*, null until first frame
    bool MenuOpen();
}
