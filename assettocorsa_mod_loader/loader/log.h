#pragma once
#include <string>
#include <vector>
#include <cstdarg>
#include "cmod.h"

struct LogEntry {
    std::string time, source, text;
    CModLogLevel level;
};

namespace Log {
    void Init(const std::wstring& path);
    void Write(const char* source, CModLogLevel level, const char* fmt, ...);
    void WriteV(const char* source, CModLogLevel level, const char* fmt, va_list args);
    std::vector<LogEntry> Snapshot();
    void Clear();
}

#define LOGI(...) Log::Write("loader", CMOD_INFO,  __VA_ARGS__)
#define LOGW(...) Log::Write("loader", CMOD_WARN,  __VA_ARGS__)
#define LOGE(...) Log::Write("loader", CMOD_ERROR, __VA_ARGS__)
