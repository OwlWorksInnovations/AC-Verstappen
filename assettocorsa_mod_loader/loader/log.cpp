#include "log.h"
#include <mutex>
#include <cstdio>
#include <ctime>
#include <share.h>

static std::mutex g_mtx;
static std::vector<LogEntry> g_entries;
static FILE* g_file = nullptr;

void Log::Init(const std::wstring& path) {
    std::lock_guard lk(g_mtx);
    g_file = _wfsopen(path.c_str(), L"w", _SH_DENYNO);  // shared, so the log can be read while the game runs
}

void Log::WriteV(const char* source, CModLogLevel level, const char* fmt, va_list args) {
    char buf[2048];
    vsnprintf(buf, sizeof(buf), fmt, args);
    if (level < CMOD_INFO || level > CMOD_ERROR) level = CMOD_INFO;

    time_t t = time(nullptr); tm lt; localtime_s(&lt, &t);
    char ts[16]; strftime(ts, sizeof(ts), "%H:%M:%S", &lt);

    static const char* lv[] = { "INFO", "WARN", "ERROR" };
    std::lock_guard lk(g_mtx);
    g_entries.push_back({ ts, source ? source : "?", buf, level });
    if (g_entries.size() > 5000) g_entries.erase(g_entries.begin(), g_entries.begin() + 1000);
    if (g_file) { fprintf(g_file, "[%s] [%s] [%s] %s\n", ts, lv[level], source ? source : "?", buf); fflush(g_file); }
}

void Log::Write(const char* source, CModLogLevel level, const char* fmt, ...) {
    va_list a; va_start(a, fmt); WriteV(source, level, fmt, a); va_end(a);
}

std::vector<LogEntry> Log::Snapshot() { std::lock_guard lk(g_mtx); return g_entries; }
void Log::Clear() { std::lock_guard lk(g_mtx); g_entries.clear(); }
