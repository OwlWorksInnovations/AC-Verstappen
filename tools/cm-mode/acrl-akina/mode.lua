-- ACRL Akina Training mode.
-- Minimal guardrails + status HUD. Resets are owned by the AiLoop Lua app;
-- this mode makes the session deterministic and shows what's missing.

local sim = ac.getSim()

local settings = ac.INIConfig.scriptSettings():mapSection('SETTINGS', {
  TRACK = 'pk_akina',
  LAYOUT = 'akina_downhill',
  AI_GRIP = 1.0,
  DISABLE_COLLISIONS = 1,
  TIME_SCALE = 1.0,
  RUN_TRAINER = 1,
})

local expectedTrack = settings.TRACK
local expectedLayout = settings.LAYOUT

local state = {
  okTrack = false,
  cars = 0,
  aiCars = 0,
  gripApplied = 0,
  customAi = false,
  permissions = false,
  extended = false,
  splineDump = false,
  lastCheck = -10,
  messages = {},
}

local function msg(s)
  ac.log('[ACRL mode] ' .. s)
  state.messages[#state.messages + 1] = os.date('%H:%M:%S ') .. s
  if #state.messages > 10 then table.remove(state.messages, 1) end
end

local function check()
  local trackOk = ac.getTrackID() == expectedTrack
  local layout = ac.getTrackLayout() or ''
  local layoutOk = layout == '' or layout == expectedLayout
  state.okTrack = trackOk and layoutOk
  state.customAi = ac.isCustomAIAllowed and ac.isCustomAIAllowed() or false
  state.extended = sim.extendedPhysics or false
  state.permissions = ac.hasTrackPermission and ac.hasTrackPermission('ALLOW_CUSTOM_AI_MANIPULATION') or false

  local cars, ai = 0, 0
  for i = 0, (sim.carsCount or 0) - 1 do
    local c = ac.getCar(i)
    if c and c.isActive then
      cars = cars + 1
      if c.isAIControlled then ai = ai + 1 end
    end
  end
  state.cars, state.aiCars = cars, ai

  -- AiLoop writes <ExtCfgState>/lua/ac_apps/AiLoop/<track>_spline.csv.
  local dump = ac.getFolder(ac.FolderID.ExtCfgState) .. '/lua/ac_apps/AiLoop/' .. ac.getTrackFullID('_') .. '_spline.csv'
  state.splineDump = io.fileExists and io.fileExists(dump) or false
end

local function applyGrip()
  local n = 0
  for i = 0, (sim.carsCount or 0) - 1 do
    local c = ac.getCar(i)
    if c and c.isActive and c.isAIControlled then
      pcall(physics.setExtraAIGrip, i, settings.AI_GRIP)
      n = n + 1
    end
  end
  state.gripApplied = n
  msg(string.format('set AI grip %.2f on %d cars', settings.AI_GRIP, n))
end

local function applySim()
  local v = settings.DISABLE_COLLISIONS == 1
  -- SimState.v1 is also set by the Python bridge; this is a best-effort hint.
  pcall(function()
    local mmf = ac.writeMemoryMappedFile('AcTools.CSP.NewBehaviour.CustomAI.SimState.v1', [[
      bool pause;
      bool restartSession;
      bool disableCollisions;
      uint8 extraSleepMs;
      float timeScale;
    ]], true)
    mmf.disableCollisions = v
    mmf.timeScale = settings.TIME_SCALE
    mmf.pause = false
  end)
  msg(string.format('sim: collisions=%s timeScale=%.2f', tostring(not v), settings.TIME_SCALE))
end

function script.update(dt)
  if sim.isReplayActive or sim.isInMainMenu then return end
  if os.clock() - state.lastCheck < 2 then return end
  state.lastCheck = os.clock()
  check()
  if state.gripApplied ~= state.aiCars and state.aiCars > 0 then
    applyGrip()
    applySim()
  end
end

function script.windowMain()
  ui.text('ACRL Training')
  ui.separator()
  ui.text(string.format('Track: %s / %s  %s', ac.getTrackID() or '?', ac.getTrackLayout() or '-', state.okTrack and 'OK' or 'WRONG'))
  ui.text(string.format('Cars: %d  AI: %d  Grip applied: %d', state.cars, state.aiCars, state.gripApplied))
  ui.text(string.format('Custom AI: %s  Extended physics: %s', tostring(state.customAi), tostring(state.extended)))
  ui.text(string.format('Track permission: %s  Spline dump: %s', tostring(state.permissions), tostring(state.splineDump)))
  ui.separator()
  if ui.button('Apply grip 100% / sim') then applyGrip(); applySim() end
  ui.sameLine()
  if ui.button('Recheck') then state.lastCheck = -10 end
  ui.separator()
  ui.text('Python (run from repo root):')
  ui.textWrapped('python -m acrl probe --cars 4 --config configs/akina_downhill.toml')
  ui.textWrapped('python -m acrl train --config configs/akina_downhill.toml')
  ui.separator()
  ui.pushFont(ui.Font.Small)
  for _, l in ipairs(state.messages) do ui.textWrapped(l) end
  ui.popFont()
  if not state.okTrack then
    ui.textColored(string.format('Select %s / %s.', expectedTrack, expectedLayout), rgbm(1,0.4,0.4,1))
  end
  if not state.customAi then
    ui.textColored('Custom AI not allowed. Enable CSP [CUSTOM_AI] and track permissions.', rgbm(1,0.4,0.4,1))
  end
end