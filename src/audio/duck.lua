-- WirePlumber saves channelVolumes, but not the stream's software gain.
-- Use the current channel balance, including edits made during dictation.
local args = (...):parse()
local targets = {}
for _, pair in ipairs(args.nodes) do
    targets[pair[1]] = pair
end

local function unchanged(volume, saved)
    if #volume ~= #saved then return false end
    for i, v in ipairs(volume) do
        local original = tonumber(saved[i]:match("^(%d+)%%$"))
        if original ~= math.floor(100 * v ^ (1 / 3) + 0.5) then return false end
    end
    return true
end

local streams = ObjectManager {
    Interest { type = "node", Constraint { "media.class", "=", "Stream/Output/Audio" } }
}
local function levels(node)
    for param in node:iterate_params("Props") do
        local props = param:parse().properties
        if props.channelVolumes and #props.channelVolumes > 0 then
            return props.channelVolumes, props.softVolumes
        end
    end
end

streams:connect("installed", function(manager)
    local fading = {}
    for node in manager:iterate() do
        local target = targets[node["bound-id"]]
        if target and target[2] == tonumber(node.properties["object.serial"]) then
            local volume, soft = levels(node)
            if volume and unchanged(volume, target[3]) then
                -- Never start a restore with a jump back down after a short take.
                local start = args.to == 100 and soft and #soft == #volume and soft or volume
                for i, v in ipairs(volume) do
                    if start[i] > v and args.to == 100 then start = volume end
                end
                fading[node] = { volume = volume, start = start }
            end
        end
    end
    local steps = math.max(1, math.ceil(args.duration / 20))
    local step = 0
    local function tick()
        step = step + 1
        for node, fade in pairs(fading) do
            local volume = levels(node)
            if not volume or #volume ~= #fade.volume then
                fading[node] = nil
            else
                local gain = { "Spa:Float" }
                for i, v in ipairs(volume) do
                    if v ~= fade.volume[i] then
                        fading[node] = nil
                        break
                    end
                    local initial = fade.start[i]
                    gain[i + 1] = initial + (v * args.to / 100 - initial) * step / steps
                end
                if fading[node] then
                    node:set_param("Props", Pod.Object {
                        "Spa:Pod:Object:Param:Props", "Props", softVolumes = Pod.Array(gain)
                    })
                end
            end
        end
        if step == steps or not next(fading) then
            Core.sync(function() Core.quit() end)
            return false
        end
        return true
    end
    if tick() then Core.timeout_add(20, tick) end
end)
streams:activate()
