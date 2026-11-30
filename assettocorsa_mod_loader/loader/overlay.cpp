// D3D11 Present hook + ImGui window showing loaded mods and logs. Toggle: INSERT.
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <shellapi.h>
#include "MinHook.h"
#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"
#include "overlay.h"
#include "log.h"
#include "mod_manager.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

using PresentFn = HRESULT(__stdcall*)(IDXGISwapChain*, UINT, UINT);
using ResizeFn  = HRESULT(__stdcall*)(IDXGISwapChain*, UINT, UINT, UINT, DXGI_FORMAT, UINT);

static PresentFn oPresent = nullptr;
static ResizeFn  oResize = nullptr;
static void* g_presentAddr = nullptr;
static void* g_resizeAddr = nullptr;
static WNDPROC oWndProc = nullptr;
static HWND g_hwnd = nullptr;
static ID3D11Device* g_dev = nullptr;
static ID3D11DeviceContext* g_ctx = nullptr;
static ID3D11RenderTargetView* g_rtv = nullptr;
static bool g_init = false;
static bool g_show = true;

static LRESULT CALLBACK HkWndProc(HWND h, UINT msg, WPARAM w, LPARAM l) {
    if (msg == WM_KEYDOWN && w == VK_INSERT) g_show = !g_show;
    if (g_show && g_init) {
        ImGui_ImplWin32_WndProcHandler(h, msg, w, l);
        ImGuiIO& io = ImGui::GetIO();
        // swallow input the overlay is using so the game doesn't also get it
        if (io.WantCaptureMouse && msg >= WM_MOUSEFIRST && msg <= WM_MOUSELAST) return 0;
        if (io.WantCaptureKeyboard && (msg == WM_KEYDOWN || msg == WM_KEYUP || msg == WM_CHAR)) return 0;
    }
    return CallWindowProcW(oWndProc, h, msg, w, l);
}

static void CreateRTV(IDXGISwapChain* sc) {
    ID3D11Texture2D* back = nullptr;
    if (SUCCEEDED(sc->GetBuffer(0, IID_PPV_ARGS(&back)))) {
        g_dev->CreateRenderTargetView(back, nullptr, &g_rtv);
        back->Release();
    }
}

static bool InitImGui(IDXGISwapChain* sc) {
    if (FAILED(sc->GetDevice(IID_PPV_ARGS(&g_dev)))) return false;
    g_dev->GetImmediateContext(&g_ctx);
    DXGI_SWAP_CHAIN_DESC d; sc->GetDesc(&d);
    g_hwnd = d.OutputWindow;

    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
    ImGui::StyleColorsDark();
    ImGui_ImplWin32_Init(g_hwnd);
    ImGui_ImplDX11_Init(g_dev, g_ctx);
    CreateRTV(sc);
    oWndProc = (WNDPROC)SetWindowLongPtrW(g_hwnd, GWLP_WNDPROC, (LONG_PTR)HkWndProc);
    LOGI("ImGui overlay ready (press INSERT to toggle)");
    return true;
}

static void DrawUI() {
    ImGui::SetNextWindowSize({ 720, 440 }, ImGuiCond_FirstUseEver);
    if (!ImGui::Begin("cmod loader", &g_show)) { ImGui::End(); return; }

    auto mods = ModManager::Snapshot();
    if (ImGui::Button("Open cmods folder"))
        ShellExecuteW(nullptr, L"open", ModManager::Dir().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    ImGui::SameLine(); ImGui::TextDisabled("Drop 64-bit .dll mods into cmods/ - they load automatically.");

    if (ImGui::CollapsingHeader("Modules", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::BeginTable("mods", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn("Name"); ImGui::TableSetupColumn("Status");
            ImGui::TableSetupColumn("Base"); ImGui::TableSetupColumn("Actions");
            ImGui::TableHeadersRow();
            for (auto& m : mods) {
                ImGui::PushID(m.name.c_str());
                ImGui::TableNextRow();
                ImGui::TableNextColumn(); ImGui::TextUnformatted(m.name.c_str());
                ImGui::TableNextColumn();
                if (m.failed)      ImGui::TextColored({ 1, .35f, .35f, 1 }, "Error: %s", m.error.c_str());
                else if (m.loaded) ImGui::TextColored({ .4f, 1, .4f, 1 }, "Loaded");
                else               ImGui::TextDisabled("Unloaded");
                ImGui::TableNextColumn(); ImGui::Text("%p", m.base);
                ImGui::TableNextColumn();
                if (ImGui::SmallButton("Reload")) ModManager::Reload(m.name);
                ImGui::SameLine();
                if (m.loaded && ImGui::SmallButton("Unload")) ModManager::Unload(m.name);
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
        if (mods.empty()) ImGui::TextDisabled("No modules in cmods/ yet.");
    }

    if (ImGui::CollapsingHeader("Logs", ImGuiTreeNodeFlags_DefaultOpen)) {
        static ImGuiTextFilter filter;
        static bool autoScroll = true;
        filter.Draw("Filter", 200); ImGui::SameLine();
        ImGui::Checkbox("Auto-scroll", &autoScroll); ImGui::SameLine();
        if (ImGui::Button("Clear")) Log::Clear();

        ImGui::BeginChild("log", { 0, 0 }, ImGuiChildFlags_Borders, ImGuiWindowFlags_HorizontalScrollbar);
        static const ImVec4 col[] = { { .85f, .85f, .85f, 1 }, { 1, .8f, .3f, 1 }, { 1, .35f, .35f, 1 } };
        for (auto& e : Log::Snapshot()) {
            if (!filter.PassFilter(e.source.c_str()) && !filter.PassFilter(e.text.c_str())) continue;
            ImGui::TextColored(col[e.level], "[%s] [%s] %s", e.time.c_str(), e.source.c_str(), e.text.c_str());
        }
        if (autoScroll && ImGui::GetScrollY() >= ImGui::GetScrollMaxY()) ImGui::SetScrollHereY(1.0f);
        ImGui::EndChild();
    }
    ImGui::End();
}

static HRESULT __stdcall HkPresent(IDXGISwapChain* sc, UINT sync, UINT flags) {
    if (!g_init) g_init = InitImGui(sc);

    ModManager::TickAll();

    if (g_init) {
        if (!g_rtv) CreateRTV(sc);
        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::GetIO().MouseDrawCursor = g_show;
        ImGui::NewFrame();
        if (g_show) DrawUI();
        ModManager::DrawAll(g_show);  // mods may draw HUDs even when the menu is closed
        ImGui::Render();
        g_ctx->OMSetRenderTargets(1, &g_rtv, nullptr);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
    }
    return oPresent(sc, sync, flags);
}

static HRESULT __stdcall HkResize(IDXGISwapChain* sc, UINT n, UINT w, UINT h, DXGI_FORMAT f, UINT fl) {
    if (g_rtv) { g_rtv->Release(); g_rtv = nullptr; }  // must drop back-buffer refs before resize
    return oResize(sc, n, w, h, f, fl);
}

// Create a throwaway device + swap chain to read the vtable addresses.
static bool GetSwapChainVtable() {
    WNDCLASSEXW wc{ sizeof(wc), CS_CLASSDC, DefWindowProcW, 0, 0, GetModuleHandleW(nullptr) };
    wc.lpszClassName = L"cmod_dummy";
    RegisterClassExW(&wc);
    HWND hw = CreateWindowW(wc.lpszClassName, L"", WS_OVERLAPPEDWINDOW, 0, 0, 100, 100, nullptr, nullptr, wc.hInstance, nullptr);

    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount = 1;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hw;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;

    IDXGISwapChain* sc = nullptr; ID3D11Device* dev = nullptr; ID3D11DeviceContext* ctx = nullptr;
    D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
    HRESULT hr = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &fl, 1,
                                               D3D11_SDK_VERSION, &sd, &sc, &dev, nullptr, &ctx);
    if (SUCCEEDED(hr)) {
        void** vt = *(void***)sc;
        g_presentAddr = vt[8];   // IDXGISwapChain::Present
        g_resizeAddr  = vt[13];  // IDXGISwapChain::ResizeBuffers
        sc->Release(); dev->Release(); ctx->Release();
    }
    DestroyWindow(hw);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    return SUCCEEDED(hr);
}

void* Overlay::Context() { return g_init ? ImGui::GetCurrentContext() : nullptr; }
bool Overlay::MenuOpen() { return g_show; }

bool Overlay::Install() {
    if (!GetSwapChainVtable()) { LOGE("Could not create dummy D3D11 device"); return false; }
    MH_STATUS st = MH_Initialize();
    if (st != MH_OK && st != MH_ERROR_ALREADY_INITIALIZED) { LOGE("MH_Initialize failed"); return false; }
    if (MH_CreateHook(g_presentAddr, &HkPresent, (void**)&oPresent) != MH_OK ||
        MH_CreateHook(g_resizeAddr, &HkResize, (void**)&oResize) != MH_OK) {
        LOGE("Failed to create D3D11 hooks"); return false;
    }
    MH_EnableHook(MH_ALL_HOOKS);
    LOGI("Hooked IDXGISwapChain::Present at %p", g_presentAddr);
    return true;
}

void Overlay::Uninstall() {
    MH_DisableHook(MH_ALL_HOOKS);
    MH_Uninitialize();
    Sleep(100);
    if (oWndProc && g_hwnd) SetWindowLongPtrW(g_hwnd, GWLP_WNDPROC, (LONG_PTR)oWndProc);
    if (g_init) {
        ImGui_ImplDX11_Shutdown(); ImGui_ImplWin32_Shutdown(); ImGui::DestroyContext();
        if (g_rtv) g_rtv->Release();
        g_init = false;
    }
}
