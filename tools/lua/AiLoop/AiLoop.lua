--[[
  AI Loop — per-car start/finish loop controller.

  Adapted from Dynamic Return (CSP default apps, MIT, author x4fab):
  https://github.com/ac-custom-shaders-patch/app-csp-defaults/tree/main/DynamicReturn

  The original app loops the *player* car between two spline positions by saving
  its full car state and loading it back. This version does the same for every
  car in the session, headless, so N agents can run continuously in one AC
  instance instead of one instance per agent.

  Two reset strategies (CONFIG.mode):

    'reset'  physics.setAICarPosition() + zero velocity + resetCarState()
             Deterministic, zero-speed episode start. Use for RL.

    'loop'   ac.loadCarState() from a state captured at the start line.
             Restores velocity, gear, engine and damage, so the car keeps its
             speed through the loop. This is the iRacing "quick reset" feel.
             Use for continuous demo laps / DAgger rollouts.

  Per-car APIs require CSP >= 0.3.0.

  Config is persisted per track to:
    Documents/Assetto Corsa/cfg/extension/state/lua/ac_apps/AiLoop/<track id>.ini
  Reset counters are written to:
    Documents/Assetto Corsa/cfg/extension/state/lua/ac_apps/AiLoop/<track id>.state.csv
]]

local sim = ac.getSim()

-- Track length in metres. sim.trackLengthM is not present on every CSP build,
-- so fall back to measuring the AI spline directly.
local measuredLength
local function trackLength()
  local l = sim.trackLengthM
  if l and l > 100 then return l end
  if ac.getTrackLength then
    local ok, v = pcall(ac.getTrackLength)
    if ok and v and v > 100 then return v end
  end
  if measuredLength then return measuredLength end
  local ok, total = pcall(function()
    local prev, sum = nil, 0
    for k = 0, 2000 do
      local p = ac.trackProgressToWorldCoordinate(k / 2000)
      if prev then sum = sum + p:distance(prev) end
      prev = p
    end
    return sum
  end)
  measuredLength = (ok and total and total > 100) and total or 0
  return measuredLength
end

local CONFIG = {
  -- Spline positions, 0..1 along fast_lane.ai.
  startPoint      = 0.002,
  finishPoint     = 0.995,

  mode            = 'reset',   -- 'reset' | 'loop'

  -- Seconds to pin the car at zero velocity after a teleport, so it doesn't
  -- roll away while the suspension settles.
  holdSeconds     = 0.20,

  -- Repair damage and refill fuel on every reset. Keeps episodes comparable.
  resetDamage     = true,

  -- AI cars get 120% grip by default in AC. Set to 1.0 for realistic physics.
  -- Applied to AI-controlled cars on reset and first sight.
  aiGrip          = 1.0,

  -- Reset when >= 2 wheels are off valid track for offTrackSeconds.
  -- Off for RL: the harness should decide when an episode ends.
  offTrackReset   = false,
  offTrackSeconds = 1.5,

  -- Reset when slower than stuckSpeedKmh for stuckSeconds, past the start line.
  stuckSpeedKmh   = 3.0,
  stuckSeconds    = 8.0,

  -- Write reset counters for the external harness to poll.
  writeStateFile  = true,
}

-- ---------------------------------------------------------------------------
-- Config persistence

local configPath, statePath, splinePath
local configLoaded = false

local function loadConfig()
  if not configPath then return end
  local ok, text = pcall(io.load, configPath)
  if not ok or not text then return end
  for k, v in text:gmatch('([%w_]+)%s*=%s*([^%r%n]*)') do
    local cur = CONFIG[k]
    if cur ~= nil then
      if type(cur) == 'number' then
        CONFIG[k] = tonumber(v) or cur
      elseif type(cur) == 'boolean' then
        CONFIG[k] = (v == '1' or v == 'true')
      else
        CONFIG[k] = v
      end
    end
  end
end

local function saveConfig()
  if not configPath then return end
  local lines = {}
  for k, v in pairs(CONFIG) do
    if type(v) == 'boolean' then v = v and '1' or '0' end
    lines[#lines + 1] = k .. '=' .. tostring(v)
  end
  table.sort(lines)
  pcall(io.createFileDir, configPath)
  pcall(io.saveAsync, configPath, table.concat(lines, '\n') .. '\n')
end

local function ensurePaths()
  if configPath then return end
  local dir = ac.getFolder(ac.FolderID.ScriptConfig)
  local id = ac.getTrackFullID('_')
  configPath = dir .. '/' .. id .. '.ini'
  statePath  = dir .. '/' .. id .. '.state.csv'
  splinePath = dir .. '/' .. id .. '_spline.csv'
end

-- ---------------------------------------------------------------------------
-- Centreline dump for the Python trainer (spline_pos,x,y,z,left,right).
-- Written once per session. The trainer finds it under the AiLoop state folder
-- and copies it into the repo's spline/ directory.

local splineDumped = false

local function dumpSpline()
  if splineDumped or not splinePath then return end
  local length = trackLength()
  if length < 100 then return end
  splineDumped = true
  local n = math.max(500, math.floor(length))   -- ~1 sample per metre
  local lines = { ('# track=%s length_m=%.2f samples=%d'):format(ac.getTrackFullID('/'), length, n),
                  'spline_pos,x,y,z,left,right' }
  for k = 0, n - 1 do
    local sp = k / n
    local p = ac.trackProgressToWorldCoordinate(sp)
    if p then
      local l, r = 4.0, 4.0
      local ok, sides = pcall(ac.getTrackAISplineSides, sp)
      if ok and sides then l, r = sides.x, sides.y end
      lines[#lines + 1] = ('%.6f,%.3f,%.3f,%.3f,%.3f,%.3f'):format(sp, p.x, p.y, p.z, l, r)
    end
  end
  pcall(io.createFileDir, splinePath)
  local ok = pcall(io.save, splinePath, table.concat(lines, '\n') .. '\n')
  ac.log(('[AiLoop] spline dump %s: %s (%d rows)'):format(ok and 'ok' or 'FAILED', splinePath, #lines - 2))
end

-- ---------------------------------------------------------------------------
-- Start pose (cached: it only changes when startPoint changes)

local startPos, startDir
local poseKey

local function rebuildStartPose()
  startPos, startDir = nil, nil
  poseKey = ('%.6f|%.1f'):format(CONFIG.startPoint, trackLength())
  if (trackLength()) < 100 then return end
  local p0 = ac.trackProgressToWorldCoordinateTo(CONFIG.startPoint, vec3())
  local p1 = ac.trackProgressToWorldCoordinateTo(CONFIG.startPoint + 1e-4, vec3())
  if not p0 or not p1 then return end
  local d = p1:sub(p0)
  if d:length() < 1e-6 then return end
  startPos = p0:clone()
  startDir = math.normalize(d)
end

local function poseIsCurrent()
  return poseKey == ('%.6f|%.1f'):format(CONFIG.startPoint, trackLength())
end

-- ---------------------------------------------------------------------------
-- Per-car state

local cars = {}
local simTime = 0
local dirty = false

local function carState(i)
  local s = cars[i]
  if not s then
    s = {
      prev = nil,        -- previous spline position
      hold = 0,          -- remaining hold time
      stuck = 0,         -- seconds below stuckSpeedKmh
      off = 0,           -- seconds with >= 2 wheels off track
      saved = nil,       -- saved car state for 'loop' mode
      gripSet = false,   -- applied aiGrip once per car
      resets = 0,
      lastReset = 0,
      reason = '',
    }
    cars[i] = s
  end
  return s
end

local function applyAiGrip(i, c, s)
  if not c.isAIControlled or s.gripSet then return end
  if CONFIG.aiGrip and CONFIG.aiGrip > 0 then
    pcall(physics.setExtraAIGrip, i, CONFIG.aiGrip)
    s.gripSet = true
  end
end

local function teleport(i, c, s, reason)
  if not startPos then return end

  if CONFIG.resetDamage then
    pcall(physics.resetCarState, i, 0.5)
  end

  if c.isAIControlled then
    pcall(physics.setAICarPosition, i, startPos, startDir)
  else
    pcall(physics.setCarPosition, i, startPos, startDir)
  end

  applyAiGrip(i, c, s)

  pcall(physics.setCarVelocity, i, vec3())
  pcall(physics.engageGear, i, 1)

  s.hold      = CONFIG.holdSeconds
  s.stuck     = 0
  s.off       = 0
  s.prev      = nil
  s.resets    = s.resets + 1
  s.lastReset = simTime
  s.reason    = reason
  dirty       = true

  ac.log(('[AiLoop] car %d -> start (%.4f), reason=%s, resets=%d')
    :format(i, CONFIG.startPoint, reason, s.resets))
end

local function writeStateFile()
  dirty = false
  if not CONFIG.writeStateFile or not statePath then return end
  local lines = { '# car,resets,sim_time,reason' }
  local count = sim.carsCount or 0
  for i = 0, count - 1 do
    local s = cars[i]
    if s and s.resets > 0 then
      lines[#lines + 1] = ('%d,%d,%.2f,%s'):format(i, s.resets, s.lastReset, s.reason)
    end
  end
  pcall(io.createFileDir, statePath)
  pcall(io.saveAsync, statePath, table.concat(lines, '\n') .. '\n')
end

-- Staggered "send everything to the start" queue.
local stagger = {}

local function queueAllToStart()
  stagger = {}
  local count = sim.carsCount or 0
  for i = 0, count - 1 do
    local c = ac.getCar(i)
    if c and c.isActive and not c.isRemote then
      stagger[#stagger + 1] = i
    end
  end
end

-- ---------------------------------------------------------------------------
-- Main loop

local function update(dt)
  if sim.isReplayActive or sim.isPaused or sim.isInMainMenu then return end
  if (trackLength()) < 100 then return end

  ensurePaths()
  if not configLoaded then
    configLoaded = true
    loadConfig()
    rebuildStartPose()
  end
  dumpSpline()
  if not poseIsCurrent() then rebuildStartPose() end

  simTime = simTime + dt

  -- Drained slowly so 39 teleports don't land in a single physics step.
  if #stagger > 0 then
    for _ = 1, math.min(2, #stagger) do
      local i = table.remove(stagger, 1)
      local c = ac.getCar(i)
      if c and c.isActive then
        teleport(i, c, carState(i), 'manual')
      end
    end
  end

  local count = sim.carsCount or 0
  for i = 0, count - 1 do
    local c = ac.getCar(i)
    if c and c.isActive and not c.isRemote then
      local s = carState(i)
      applyAiGrip(i, c, s)
      local sp = c.splinePosition

      if s.hold > 0 then
        s.hold = s.hold - dt
        pcall(physics.setCarVelocity, i, vec3())
        s.prev = sp

      else
        local didReset = false

        if s.prev then
          -- Finish line: crossing finishPoint forward.
          if s.prev < CONFIG.finishPoint and sp >= CONFIG.finishPoint then
            if CONFIG.mode == 'loop' and s.saved then
              local ok, applied = pcall(ac.loadCarState, s.saved, nil, 0, 5, i)
              if ok and applied then
                s.resets    = s.resets + 1
                s.lastReset = simTime
                s.reason    = 'finish-loop'
                s.prev      = nil
                dirty       = true
              else
                teleport(i, c, s, 'finish-fallback')
              end
            else
              teleport(i, c, s, 'finish')
            end
            didReset = true

          -- Closed spline wrapping past 1.0 back to 0.0.
          elseif s.prev > 0.5 and sp < 0.1 then
            teleport(i, c, s, 'wrap')
            didReset = true
          end
        end

        if not didReset then
          -- Capture a state at the start line for seamless looping.
          if CONFIG.mode == 'loop' and not s.saved
            and sp >= CONFIG.startPoint and sp < CONFIG.startPoint + 0.004
            and c.speedKmh > 5 then
            ac.saveCarStateAsync(function (err, data)
              if data then s.saved = data end
            end, i)
          end

          -- Stuck.
          if sp > CONFIG.startPoint + 0.001 and c.speedKmh < CONFIG.stuckSpeedKmh then
            s.stuck = s.stuck + dt
            if s.stuck > CONFIG.stuckSeconds then
              teleport(i, c, s, 'stuck')
            end
          else
            s.stuck = 0
          end

          -- Off track.
          if CONFIG.offTrackReset then
            local offWheels = 0
            for w = 0, 3 do
              local wheel = c.wheels[w]
              if wheel and not wheel.surfaceValidTrack then
                offWheels = offWheels + 1
              end
            end
            if offWheels >= 2 then
              s.off = s.off + dt
              if s.off > CONFIG.offTrackSeconds then
                teleport(i, c, s, 'offtrack')
              end
            else
              s.off = 0
            end
          end

          s.prev = sp
        end
      end
    end
  end

  if dirty then writeStateFile() end
end

-- ---------------------------------------------------------------------------
-- Window

function script.windowMain(dt)
  ensurePaths()

  local me = ac.getCar(0)

  ui.text(('Mode: %s    Cars: %d    Track: %.0f m')
    :format(CONFIG.mode, sim.carsCount or 0, trackLength()))
  ui.text(('Start: %.4f    Finish: %.4f    Hold: %.2f s')
    :format(CONFIG.startPoint, CONFIG.finishPoint, CONFIG.holdSeconds))

  if ui.button('Set start at my car', vec2(170, 0)) and me then
    CONFIG.startPoint = me.splinePosition
    rebuildStartPose()
    saveConfig()
  end
  ui.sameLine(0, 4)
  if ui.button('Set finish at my car', vec2(170, 0)) and me then
    CONFIG.finishPoint = math.min(0.9999, me.splinePosition)
    saveConfig()
  end

  if ui.button(('Mode: %s'):format(CONFIG.mode), vec2(170, 0)) then
    CONFIG.mode = CONFIG.mode == 'reset' and 'loop' or 'reset'
    for i = 0, (sim.carsCount or 0) - 1 do
      local s = cars[i]
      if s then s.saved = nil end
    end
    saveConfig()
  end
  ui.sameLine(0, 4)
  if ui.button('Send all to start', vec2(170, 0)) then
    queueAllToStart()
  end

  ui.separator()
  ui.pushFont(ui.Font.Small)
  local shown = 0
  for i = 0, (sim.carsCount or 0) - 1 do
    local s = cars[i]
    if s and s.resets > 0 and shown < 6 then
      ui.text(('car %d: %d resets, last %s at %.1f s')
        :format(i, s.resets, s.reason, s.lastReset))
      shown = shown + 1
    end
  end
  if shown == 0 then
    ui.text('No resets yet.')
  end
  ui.popFont()
end


-- Errors inside update() would otherwise vanish (they only show in the Lua
-- Debug app). Write the first one next to the config so it can be read.
local errorWritten = false
function script.update(dt)
  local ok, err = pcall(update, dt)
  if not ok and not errorWritten then
    errorWritten = true
    ensurePaths()
    ac.log('[AiLoop] update error: ' .. tostring(err))
    if configPath then
      pcall(io.save, configPath:gsub('%.ini$', '.error.txt'), tostring(err) .. '
' .. debug.traceback())
    end
  end
end
