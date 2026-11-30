#pragma once
namespace AcrlBridge {
    void Install();    // hooks the game; safe to call once from the loader thread
    void Heartbeat();  // call periodically (render thread) for status logging
}
