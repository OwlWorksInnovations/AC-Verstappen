// cmod_injector: finds acs.exe, writes the loader DLL path into its memory and
// runs LoadLibraryW there with a remote thread.
// Usage: cmod_injector.exe [path\to\cmod_loader.dll]   (defaults to the DLL next to this exe)
#include <windows.h>
#include <tlhelp32.h>
#include <cstdio>
#include <string>

static DWORD FindProcess(const wchar_t* name) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    PROCESSENTRY32W pe{ sizeof(pe) };
    DWORD pid = 0;
    for (BOOL ok = Process32FirstW(snap, &pe); ok; ok = Process32NextW(snap, &pe))
        if (_wcsicmp(pe.szExeFile, name) == 0) { pid = pe.th32ProcessID; break; }
    CloseHandle(snap);
    return pid;
}

int wmain(int argc, wchar_t** argv) {
    wchar_t dll[MAX_PATH];
    if (argc > 1) GetFullPathNameW(argv[1], MAX_PATH, dll, nullptr);
    else {
        GetModuleFileNameW(nullptr, dll, MAX_PATH);
        std::wstring s = dll; s = s.substr(0, s.find_last_of(L"\\/")) + L"\\cmod_loader.dll";
        wcscpy_s(dll, s.c_str());
    }
    if (GetFileAttributesW(dll) == INVALID_FILE_ATTRIBUTES) { wprintf(L"Loader DLL not found: %s\n", dll); return 1; }

    wprintf(L"Waiting for acs.exe (start Assetto Corsa)...\n");
    DWORD pid;
    while (!(pid = FindProcess(L"acs.exe"))) Sleep(500);
    wprintf(L"Found acs.exe PID %lu\n", pid);
    Sleep(3000); // let the game initialise before loading

    HANDLE proc = OpenProcess(PROCESS_CREATE_THREAD | PROCESS_QUERY_INFORMATION | PROCESS_VM_OPERATION |
                              PROCESS_VM_WRITE | PROCESS_VM_READ, FALSE, pid);
    if (!proc) { wprintf(L"OpenProcess failed (%lu) - try running as administrator\n", GetLastError()); return 1; }

    size_t bytes = (wcslen(dll) + 1) * sizeof(wchar_t);
    void* remote = VirtualAllocEx(proc, nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!remote || !WriteProcessMemory(proc, remote, dll, bytes, nullptr)) {
        wprintf(L"Writing to process memory failed (%lu)\n", GetLastError()); return 1;
    }

    auto loadLib = (LPTHREAD_START_ROUTINE)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "LoadLibraryW");
    HANDLE th = CreateRemoteThread(proc, nullptr, 0, loadLib, remote, 0, nullptr);
    if (!th) { wprintf(L"CreateRemoteThread failed (%lu)\n", GetLastError()); return 1; }
    WaitForSingleObject(th, 10000);
    DWORD code = 0; GetExitCodeThread(th, &code);
    VirtualFreeEx(proc, remote, 0, MEM_RELEASE);
    CloseHandle(th); CloseHandle(proc);

    if (!code) { wprintf(L"LoadLibraryW failed inside acs.exe\n"); return 1; }
    wprintf(L"Loader injected. Press INSERT in game to toggle the window.\n");
    return 0;
}
