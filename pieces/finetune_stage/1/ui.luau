--!strict

-- Stable Diffusion 1.5 Fine-Tune & Fork stage UI piece.
-- Renders one single panel ("Fine-Tune") answering:
-- "What did the fork change in what the model draws?"
-- Decisive visual: paired samples from the parent run (finetune-1, lr = 1e-4) and the fork
-- (finetune-2, lr = 1e-3), same prompt and seed at the same step, side by side on one
-- shared step scrubber.
-- Supporting number: total Frobenius norm of the LoRA update ||dW||_F across all 32 groups.
-- Loss: quiet subordinate EMA sparkline at the bottom (~13% height), never the main chart.

local SIDE = 128
local PIXELS_PER_IMG = SIDE * SIDE
local TOTAL_POINTS = PIXELS_PER_IMG * 2
local DEFAULT_FORK_STEP = 800
local LOSS_EMA_ALPHA = 0.03
local LOSS_Y_MAX = 0.50

-- Sternbild warm dark surfaces & semantic run accents.
local COL_STAGE_DEEP = theme.rgba(18, 17, 15, 255)
local COL_BG_CARD = theme.rgba(24, 23, 21, 245)
local COL_BG_SUBTLE = theme.rgba(30, 29, 25, 238)
local COL_BG_PILL = theme.rgba(20, 19, 17, 228)
local COL_BORDER = theme.rgba(61, 60, 57, 255)
local COL_BORDER_SOFT = theme.rgba(48, 47, 43, 255)
local COL_TRACK_BG = theme.rgba(42, 41, 37, 255)
local COL_GRID = theme.rgba(46, 45, 41, 180)

local COL_PARENT = theme.rgba(70, 119, 173, 255)        -- #4677ad steel blue
local COL_PARENT_TEXT = theme.rgba(124, 168, 217, 255)  -- #7ca8d9 legible steel blue on dark
local COL_PARENT_SOFT = theme.rgba(70, 119, 173, 185)
local COL_FORK = theme.rgba(60, 169, 156, 255)          -- #3ca99c seafoam teal
local COL_FORK_TEXT = theme.rgba(88, 199, 186, 255)     -- #58c7ba legible teal on dark
local COL_FORK_SOFT = theme.rgba(60, 169, 156, 185)
local COL_BRONZE = theme.rgba(179, 139, 89, 255)        -- #b38b59 warm bronze
local COL_BRONZE_TEXT = theme.rgba(209, 169, 116, 255)  -- #d1a974 legible bronze on dark
local COL_BRONZE_DIM = theme.rgba(179, 139, 89, 150)
local COL_BRONZE_FILL = theme.rgba(52, 42, 30, 232)

local COL_TEXT_BRIGHT = theme.rgba(239, 236, 231, 255)  -- #efece7
local COL_TEXT_ATTN = theme.rgba(213, 212, 208, 255)    -- #d5d4d0
local COL_TEXT_MUTED = theme.rgba(165, 164, 162, 255)   -- #a5a4a2
local COL_TEXT_FAINT = theme.rgba(124, 122, 118, 255)   -- #7c7a76
local COL_CROSS_SHADOW = theme.rgba(12, 11, 10, 185)
local COL_CROSS_INK = theme.rgba(239, 236, 231, 215)

-- Card world coordinates inside the pan_zoom hero viewport.
-- Each card is 1.0 x 1.0 in world space with a 0.085 center gutter.
local LEFT_X0 = -1.0425
local LEFT_X1 = -0.0425
local RIGHT_X0 = 0.0425
local RIGHT_X1 = 1.0425
local CARD_Y_TOP = 0.5
local CARD_Y_BOT = -0.5

-- ---- Preallocated GPU point buffers for the paired 128x128 samples ----

local CELL_WORLD = 1.0 / SIDE
local POINT_RADIUS_WORLD = CELL_WORLD * 0.75 -- covers 1x1 texel square including diagonal corners (0.7071) at any DPI

local pts_xs: { number } = table.create(TOTAL_POINTS, 0.0)
local pts_ys: { number } = table.create(TOTAL_POINTS, 0.0)
local pts_radii: { number } = table.create(TOTAL_POINTS, POINT_RADIUS_WORLD)
local pts_cols: { number } = table.create(TOTAL_POINTS, COL_STAGE_DEEP)
local grid_initialized = false

-- Module-local cached parent RGB bytes (3 * 16384) so dimming for pre-fork costs zero re-reads.
local parent_rgb_r: { number } = table.create(PIXELS_PER_IMG, 24)
local parent_rgb_g: { number } = table.create(PIXELS_PER_IMG, 23)
local parent_rgb_b: { number } = table.create(PIXELS_PER_IMG, 21)
local has_parent_pixels = false
local has_fork_pixels = false

local cached_p_sig = -1.0
local cached_f_sig = -1.0
local cached_right_mode = "" -- "fork" | "prefork" | "empty"
local cached_right_sig = -1.0

-- Cached metadata (refreshed on step/count changes or periodic live polls).
local parent_sample_steps: { number } = {}
local fork_sample_steps: { number } = {}
local merged_steps: { number } = {}

local parent_norm_steps: { number } = {}
local parent_norm_totals: { number } = {}
local fork_norm_steps: { number } = {}
local fork_norm_totals: { number } = {}

local parent_ema_x: { number } = {}
local parent_ema_y: { number } = {}
local parent_ema_last = -1.0
local fork_ema_x: { number } = {}
local fork_ema_y: { number } = {}
local fork_ema_last = -1.0
local fork_loss_max_x = 0.0
local parent_loss_max_x = 0.0

local last_meta_poll_frame = -1000
local last_img_poll_frame = -1000
local settle_frames = 3
local last_want_p_idx = -999
local last_want_f_idx = -999
local last_selected_step = -999
local last_fork_loss_start = -1
local fork_requested = false

-- Scrub interaction state
local scrub_dragging = false
local loss_dragging = false

-- ---- Helpers ----

local ALPHA_OPAQUE = 4278190080 -- 0xFF000000 (ABGR u32 layout matching theme.rgba)
local HUGE = math.huge

local function is_finite(v: number): boolean
	return v == v and v > -HUGE and v < HUGE
end

local function clamp_u8(v: number?): number
	if v == nil then
		return 0
	end
	if not (v == v and v > -HUGE and v < HUGE) then
		return 0
	end
	if v <= 0 then
		return 0
	end
	if v >= 255 then
		return 255
	end
	return v // 1
end

local function init_point_grid(): ()
	if grid_initialized then
		return
	end
	local cell = 1.0 / SIDE
	local idx = 1
	for r = 0, SIDE - 1 do
		local wy = CARD_Y_TOP - (r + 0.5) * cell
		for c = 0, SIDE - 1, 4 do
			pts_xs[idx] = LEFT_X0 + (c + 0.5) * cell
			pts_ys[idx] = wy
			pts_xs[idx + 1] = LEFT_X0 + (c + 1.5) * cell
			pts_ys[idx + 1] = wy
			pts_xs[idx + 2] = LEFT_X0 + (c + 2.5) * cell
			pts_ys[idx + 2] = wy
			pts_xs[idx + 3] = LEFT_X0 + (c + 3.5) * cell
			pts_ys[idx + 3] = wy
			idx += 4
		end
	end
	for r = 0, SIDE - 1 do
		local wy = CARD_Y_TOP - (r + 0.5) * cell
		for c = 0, SIDE - 1, 4 do
			pts_xs[idx] = RIGHT_X0 + (c + 0.5) * cell
			pts_ys[idx] = wy
			pts_xs[idx + 1] = RIGHT_X0 + (c + 1.5) * cell
			pts_ys[idx + 1] = wy
			pts_xs[idx + 2] = RIGHT_X0 + (c + 2.5) * cell
			pts_ys[idx + 2] = wy
			pts_xs[idx + 3] = RIGHT_X0 + (c + 3.5) * cell
			pts_ys[idx + 3] = wy
			idx += 4
		end
	end
	grid_initialized = true
end

local function tensor_fingerprint(vals: { number }): number
	local n = #vals
	if n < 16 then
		return -1.0
	end
	local s1 = clamp_u8(vals[1])
	local s2 = clamp_u8(vals[math.floor(n * 0.17) + 1])
	local s3 = clamp_u8(vals[math.floor(n * 0.37) + 1])
	local s4 = clamp_u8(vals[math.floor(n * 0.53) + 1])
	local s5 = clamp_u8(vals[math.floor(n * 0.71) + 1])
	local s6 = clamp_u8(vals[math.floor(n * 0.89) + 1])
	local s7 = clamp_u8(vals[n - 2])
	return s1 + s2 * 3.0 + s3 * 7.0 + s4 * 13.0 + s5 * 19.0 + s6 * 29.0 + s7 * 37.0 + n * 0.001
end

local function pack_parent_tensor(t: TensorData): boolean
	local vals = t.values
	local n = #vals
	local ch = if #t.shape >= 3 then (t.shape[3] or 4) else 4
	if ch < 3 or n < PIXELS_PER_IMG * ch then
		return false
	end
	local sig = tensor_fingerprint(vals)
	if has_parent_pixels and sig == cached_p_sig then
		return false
	end
	local step_ch = ch * 4
	local b = 0
	for i = 1, PIXELS_PER_IMG, 4 do
		local r0 = vals[b + 1] or 0
		r0 = if r0 == r0 and r0 > 0 and r0 < HUGE then (if r0 >= 255 then 255 else r0 // 1) else 0
		local g0 = vals[b + 2] or 0
		g0 = if g0 == g0 and g0 > 0 and g0 < HUGE then (if g0 >= 255 then 255 else g0 // 1) else 0
		local b0 = vals[b + 3] or 0
		b0 = if b0 == b0 and b0 > 0 and b0 < HUGE then (if b0 >= 255 then 255 else b0 // 1) else 0
		parent_rgb_r[i] = r0
		parent_rgb_g[i] = g0
		parent_rgb_b[i] = b0
		pts_cols[i] = ALPHA_OPAQUE + r0 + g0 * 256 + b0 * 65536

		local o1 = b + ch
		local r1 = vals[o1 + 1] or 0
		r1 = if r1 == r1 and r1 > 0 and r1 < HUGE then (if r1 >= 255 then 255 else r1 // 1) else 0
		local g1 = vals[o1 + 2] or 0
		g1 = if g1 == g1 and g1 > 0 and g1 < HUGE then (if g1 >= 255 then 255 else g1 // 1) else 0
		local b1 = vals[o1 + 3] or 0
		b1 = if b1 == b1 and b1 > 0 and b1 < HUGE then (if b1 >= 255 then 255 else b1 // 1) else 0
		parent_rgb_r[i + 1] = r1
		parent_rgb_g[i + 1] = g1
		parent_rgb_b[i + 1] = b1
		pts_cols[i + 1] = ALPHA_OPAQUE + r1 + g1 * 256 + b1 * 65536

		local o2 = o1 + ch
		local r2 = vals[o2 + 1] or 0
		r2 = if r2 == r2 and r2 > 0 and r2 < HUGE then (if r2 >= 255 then 255 else r2 // 1) else 0
		local g2 = vals[o2 + 2] or 0
		g2 = if g2 == g2 and g2 > 0 and g2 < HUGE then (if g2 >= 255 then 255 else g2 // 1) else 0
		local b2 = vals[o2 + 3] or 0
		b2 = if b2 == b2 and b2 > 0 and b2 < HUGE then (if b2 >= 255 then 255 else b2 // 1) else 0
		parent_rgb_r[i + 2] = r2
		parent_rgb_g[i + 2] = g2
		parent_rgb_b[i + 2] = b2
		pts_cols[i + 2] = ALPHA_OPAQUE + r2 + g2 * 256 + b2 * 65536

		local o3 = o2 + ch
		local r3 = vals[o3 + 1] or 0
		r3 = if r3 == r3 and r3 > 0 and r3 < HUGE then (if r3 >= 255 then 255 else r3 // 1) else 0
		local g3 = vals[o3 + 2] or 0
		g3 = if g3 == g3 and g3 > 0 and g3 < HUGE then (if g3 >= 255 then 255 else g3 // 1) else 0
		local b3 = vals[o3 + 3] or 0
		b3 = if b3 == b3 and b3 > 0 and b3 < HUGE then (if b3 >= 255 then 255 else b3 // 1) else 0
		parent_rgb_r[i + 3] = r3
		parent_rgb_g[i + 3] = g3
		parent_rgb_b[i + 3] = b3
		pts_cols[i + 3] = ALPHA_OPAQUE + r3 + g3 * 256 + b3 * 65536

		b += step_ch
	end
	cached_p_sig = sig
	has_parent_pixels = true
	return true
end

local function write_right_prefork_from_parent(): ()
	if not has_parent_pixels then
		if cached_right_mode ~= "empty" then
			for i = 1, PIXELS_PER_IMG, 4 do
				local o = PIXELS_PER_IMG + i
				pts_cols[o] = COL_BG_SUBTLE
				pts_cols[o + 1] = COL_BG_SUBTLE
				pts_cols[o + 2] = COL_BG_SUBTLE
				pts_cols[o + 3] = COL_BG_SUBTLE
			end
			cached_right_mode = "empty"
			cached_right_sig = -1.0
		end
		return
	end
	if cached_right_mode == "prefork" and cached_right_sig == cached_p_sig then
		return
	end
	for i = 1, PIXELS_PER_IMG, 4 do
		local o = PIXELS_PER_IMG + i
		local r0 = (parent_rgb_r[i] * 54) // 100 + 12
		r0 = if r0 == r0 and r0 > 0 and r0 < HUGE then (if r0 >= 255 then 255 else r0 // 1) else 0
		local g0 = (parent_rgb_g[i] * 51) // 100 + 11
		g0 = if g0 == g0 and g0 > 0 and g0 < HUGE then (if g0 >= 255 then 255 else g0 // 1) else 0
		local b0 = (parent_rgb_b[i] * 46) // 100 + 9
		b0 = if b0 == b0 and b0 > 0 and b0 < HUGE then (if b0 >= 255 then 255 else b0 // 1) else 0
		pts_cols[o] = ALPHA_OPAQUE + r0 + g0 * 256 + b0 * 65536

		local r1 = (parent_rgb_r[i + 1] * 54) // 100 + 12
		r1 = if r1 == r1 and r1 > 0 and r1 < HUGE then (if r1 >= 255 then 255 else r1 // 1) else 0
		local g1 = (parent_rgb_g[i + 1] * 51) // 100 + 11
		g1 = if g1 == g1 and g1 > 0 and g1 < HUGE then (if g1 >= 255 then 255 else g1 // 1) else 0
		local b1 = (parent_rgb_b[i + 1] * 46) // 100 + 9
		b1 = if b1 == b1 and b1 > 0 and b1 < HUGE then (if b1 >= 255 then 255 else b1 // 1) else 0
		pts_cols[o + 1] = ALPHA_OPAQUE + r1 + g1 * 256 + b1 * 65536

		local r2 = (parent_rgb_r[i + 2] * 54) // 100 + 12
		r2 = if r2 == r2 and r2 > 0 and r2 < HUGE then (if r2 >= 255 then 255 else r2 // 1) else 0
		local g2 = (parent_rgb_g[i + 2] * 51) // 100 + 11
		g2 = if g2 == g2 and g2 > 0 and g2 < HUGE then (if g2 >= 255 then 255 else g2 // 1) else 0
		local b2 = (parent_rgb_b[i + 2] * 46) // 100 + 9
		b2 = if b2 == b2 and b2 > 0 and b2 < HUGE then (if b2 >= 255 then 255 else b2 // 1) else 0
		pts_cols[o + 2] = ALPHA_OPAQUE + r2 + g2 * 256 + b2 * 65536

		local r3 = (parent_rgb_r[i + 3] * 54) // 100 + 12
		r3 = if r3 == r3 and r3 > 0 and r3 < HUGE then (if r3 >= 255 then 255 else r3 // 1) else 0
		local g3 = (parent_rgb_g[i + 3] * 51) // 100 + 11
		g3 = if g3 == g3 and g3 > 0 and g3 < HUGE then (if g3 >= 255 then 255 else g3 // 1) else 0
		local b3 = (parent_rgb_b[i + 3] * 46) // 100 + 9
		b3 = if b3 == b3 and b3 > 0 and b3 < HUGE then (if b3 >= 255 then 255 else b3 // 1) else 0
		pts_cols[o + 3] = ALPHA_OPAQUE + r3 + g3 * 256 + b3 * 65536
	end
	cached_right_mode = "prefork"
	cached_right_sig = cached_p_sig
end

local function pack_fork_tensor(t: TensorData): boolean
	local vals = t.values
	local n = #vals
	local ch = if #t.shape >= 3 then (t.shape[3] or 4) else 4
	if ch < 3 or n < PIXELS_PER_IMG * ch then
		return false
	end
	local sig = tensor_fingerprint(vals)
	if has_fork_pixels and cached_right_mode == "fork" and sig == cached_f_sig then
		return false
	end
	local step_ch = ch * 4
	local b = 0
	for i = 1, PIXELS_PER_IMG, 4 do
		local o = PIXELS_PER_IMG + i
		local r0 = vals[b + 1] or 0
		r0 = if r0 == r0 and r0 > 0 and r0 < HUGE then (if r0 >= 255 then 255 else r0 // 1) else 0
		local g0 = vals[b + 2] or 0
		g0 = if g0 == g0 and g0 > 0 and g0 < HUGE then (if g0 >= 255 then 255 else g0 // 1) else 0
		local b0 = vals[b + 3] or 0
		b0 = if b0 == b0 and b0 > 0 and b0 < HUGE then (if b0 >= 255 then 255 else b0 // 1) else 0
		pts_cols[o] = ALPHA_OPAQUE + r0 + g0 * 256 + b0 * 65536

		local o1 = b + ch
		local r1 = vals[o1 + 1] or 0
		r1 = if r1 == r1 and r1 > 0 and r1 < HUGE then (if r1 >= 255 then 255 else r1 // 1) else 0
		local g1 = vals[o1 + 2] or 0
		g1 = if g1 == g1 and g1 > 0 and g1 < HUGE then (if g1 >= 255 then 255 else g1 // 1) else 0
		local b1 = vals[o1 + 3] or 0
		b1 = if b1 == b1 and b1 > 0 and b1 < HUGE then (if b1 >= 255 then 255 else b1 // 1) else 0
		pts_cols[o + 1] = ALPHA_OPAQUE + r1 + g1 * 256 + b1 * 65536

		local o2 = o1 + ch
		local r2 = vals[o2 + 1] or 0
		r2 = if r2 == r2 and r2 > 0 and r2 < HUGE then (if r2 >= 255 then 255 else r2 // 1) else 0
		local g2 = vals[o2 + 2] or 0
		g2 = if g2 == g2 and g2 > 0 and g2 < HUGE then (if g2 >= 255 then 255 else g2 // 1) else 0
		local b2 = vals[o2 + 3] or 0
		b2 = if b2 == b2 and b2 > 0 and b2 < HUGE then (if b2 >= 255 then 255 else b2 // 1) else 0
		pts_cols[o + 2] = ALPHA_OPAQUE + r2 + g2 * 256 + b2 * 65536

		local o3 = o2 + ch
		local r3 = vals[o3 + 1] or 0
		r3 = if r3 == r3 and r3 > 0 and r3 < HUGE then (if r3 >= 255 then 255 else r3 // 1) else 0
		local g3 = vals[o3 + 2] or 0
		g3 = if g3 == g3 and g3 > 0 and g3 < HUGE then (if g3 >= 255 then 255 else g3 // 1) else 0
		local b3 = vals[o3 + 3] or 0
		b3 = if b3 == b3 and b3 > 0 and b3 < HUGE then (if b3 >= 255 then 255 else b3 // 1) else 0
		pts_cols[o + 3] = ALPHA_OPAQUE + r3 + g3 * 256 + b3 * 65536

		b += step_ch
	end
	cached_f_sig = sig
	cached_right_mode = "fork"
	cached_right_sig = sig
	has_fork_pixels = true
	return true
end

local function copy_steps_tensor(slot: string, dst: { number }): boolean
	local t = sources.tensor(slot)
	if t == nil or #t.values == 0 then
		table.clear(dst)
		return false
	end
	local vals = t.values
	local n = #vals
	table.clear(dst)
	for i = 1, n do
		local v = vals[i]
		if v ~= nil and is_finite(v) then
			table.insert(dst, math.floor(v + 0.5))
		end
	end
	return #dst > 0
end

local function rebuild_merged_steps(): ()
	table.clear(merged_steps)
	local seen: { [number]: boolean } = {}
	for i = 1, #parent_sample_steps do
		local st = parent_sample_steps[i]
		if not seen[st] then
			seen[st] = true
			table.insert(merged_steps, st)
		end
	end
	for i = 1, #fork_sample_steps do
		local st = fork_sample_steps[i]
		if not seen[st] then
			seen[st] = true
			table.insert(merged_steps, st)
		end
	end
	table.sort(merged_steps)
end

local function refresh_lora_norms(norms_slot: string, steps_slot: string, out_steps: { number }, out_totals: { number }): ()
	local nt = sources.tensor(norms_slot)
	local st = sources.tensor(steps_slot)
	if nt == nil or st == nil or #nt.values == 0 or #st.values == 0 then
		table.clear(out_steps)
		table.clear(out_totals)
		return
	end
	local shape = nt.shape
	local rows = if #shape >= 2 then math.floor((shape[1] or 1) + 0.5) else 1
	local cols = if #shape >= 2 then math.floor((shape[2] or 1) + 0.5) else #nt.values
	local svals = st.values
	local nvals = nt.values
	local m = math.min(cols, #svals)
	table.clear(out_steps)
	table.clear(out_totals)
	if m <= 0 or rows <= 0 then
		return
	end
	for c = 0, m - 1 do
		local raw_s = svals[c + 1]
		if raw_s ~= nil and raw_s == raw_s and raw_s > -HUGE and raw_s < HUGE then
			local sum_sq = 0.0
			local any_finite = false
			for g = 0, rows - 1 do
				local v = nvals[g * cols + c + 1]
				if v ~= nil and v == v and v > -HUGE and v < HUGE then
					sum_sq += v * v
					any_finite = true
				end
			end
			if any_finite and sum_sq == sum_sq and sum_sq > -HUGE and sum_sq < HUGE then
				table.insert(out_steps, math.floor(raw_s + 0.5))
				table.insert(out_totals, math.sqrt(math.max(0.0, sum_sq)))
			end
		end
	end
end

local function lookup_step_index(steps_list: { number }, target: number): number
	local n = #steps_list
	if n == 0 then
		return -1
	end
	local best_idx = 0
	local best_dist = math.huge
	for i = 1, n do
		local st = steps_list[i]
		local d = math.abs(st - target)
		if d < best_dist or (d == best_dist and st <= target) then
			best_dist = d
			best_idx = i - 1
		end
	end
	return best_idx
end

local function lookup_norm_at_step(steps_list: { number }, totals: { number }, target: number): (number?, number?)
	local n = #steps_list
	if n == 0 or #totals < n then
		return nil, nil
	end
	local chosen = 1
	for i = 1, n do
		if steps_list[i] <= target then
			chosen = i
		else
			break
		end
	end
	return totals[chosen], steps_list[chosen]
end

local function compute_ema_series(
	xs: { number },
	ys: { number },
	x_offset: number,
	seed_ema: number?,
	out_x: { number },
	out_y: { number }
): (number, number)
	table.clear(out_x)
	table.clear(out_y)
	local n = math.min(#xs, #ys)
	if n == 0 or not is_finite(x_offset) then
		return -1.0, 0.0
	end
	-- Decimate smoothly to at most ~240 polyline points for fast crisp rendering.
	local stride = math.max(1, math.floor(n / 240))
	local ema: number? = if seed_ema ~= nil and is_finite(seed_ema) then seed_ema else nil
	local max_x = 0.0
	local last_kept_i = 0
	local last_x = 0.0
	local last_ema: number? = nil
	for i = 1, n do
		local raw_x = xs[i]
		local raw_y = ys[i]
		if
			raw_x ~= nil
			and raw_y ~= nil
			and raw_x == raw_x
			and raw_x > -HUGE
			and raw_x < HUGE
			and raw_y == raw_y
			and raw_y > -HUGE
			and raw_y < HUGE
		then
			local x = raw_x + x_offset
			if x == x and x > -HUGE and x < HUGE then
				local next_ema: number
				if ema == nil then
					next_ema = raw_y
				else
					next_ema = LOSS_EMA_ALPHA * raw_y + (1.0 - LOSS_EMA_ALPHA) * ema
				end
				if next_ema == next_ema and next_ema > -HUGE and next_ema < HUGE then
					ema = next_ema
					if x > max_x then
						max_x = x
					end
					last_x = x
					last_ema = next_ema
					if #out_x == 0 or i == n or (i % stride == 0) then
						table.insert(out_x, x)
						table.insert(out_y, next_ema)
						last_kept_i = i
					end
				end
			end
		end
	end
	if last_ema ~= nil and last_kept_i < n and (#out_x == 0 or out_x[#out_x] ~= last_x) then
		table.insert(out_x, last_x)
		table.insert(out_y, last_ema)
	end
	return ema or -1.0, max_x
end

local function lookup_ema_at_step(xs: { number }, ys: { number }, target: number): number?
	local n = math.min(#xs, #ys)
	if n == 0 then
		return nil
	end
	local chosen = 1
	for i = 1, n do
		if xs[i] <= target then
			chosen = i
		else
			break
		end
	end
	return ys[chosen]
end

local function detected_fork_step(): number
	if #fork_sample_steps > 0 then
		return fork_sample_steps[1]
	end
	if #fork_norm_steps > 0 then
		return fork_norm_steps[1]
	end
	local raw_fls = state.get("fork_loss_start")
	if type(raw_fls) == "number" and is_finite(raw_fls) then
		local fls = math.floor(raw_fls + 0.5)
		if fls > 0 then
			return fls
		end
	end
	return DEFAULT_FORK_STEP
end

local function refresh_metadata(): ()
	copy_steps_tensor("parent_sample_steps", parent_sample_steps)
	copy_steps_tensor("fork_sample_steps", fork_sample_steps)
	rebuild_merged_steps()

	refresh_lora_norms("parent_lora_norms", "parent_lora_norm_steps", parent_norm_steps, parent_norm_totals)
	refresh_lora_norms("fork_lora_norms", "fork_lora_norm_steps", fork_norm_steps, fork_norm_totals)

	local p_loss = sources.series("parent_loss")
	if p_loss ~= nil and #p_loss.y > 0 then
		parent_ema_last, parent_loss_max_x = compute_ema_series(
			p_loss.x,
			p_loss.y,
			1.0,
			nil,
			parent_ema_x,
			parent_ema_y
		)
	else
		table.clear(parent_ema_x)
		table.clear(parent_ema_y)
		parent_ema_last = -1.0
		parent_loss_max_x = 0.0
	end

	local raw_fls = state.get("fork_loss_start")
	local cur_fls = if type(raw_fls) == "number" and is_finite(raw_fls)
		then math.max(0, math.floor(raw_fls + 0.5))
		else 0

	local f_loss = sources.series("fork_loss")
	if f_loss ~= nil and #f_loss.y > 0 then
		-- Caliper's slice transform drops the sliced prefix and re-indexes series.x from 0.
		-- When fork_loss_raw came from run.fork at step K, leading NaNs are skipped in
		-- sources.series("fork_loss") while preserving their indices, so first_x >= 1.0
		-- reveals the remaining NaN prefix length. Advance fork_loss_start past those NaNs
		-- so blueprint.check sees zero nan_values on fork_loss.
		local raw_first_x = f_loss.x[1] or 0.0
		local first_x = if is_finite(raw_first_x) then raw_first_x else 0.0
		if first_x >= 1.0 then
			local next_fls = cur_fls + math.floor(first_x + 0.5)
			if next_fls ~= cur_fls then
				state.set("fork_loss_start", next_fls)
				settle_frames = math.max(settle_frames, 3)
			end
		end

		local f_step = detected_fork_step()
		local x_shift = if cur_fls > 0
			then (cur_fls + 1.0)
			elseif first_x >= 1.0 then 1.0
			else (f_step + 1.0)
		local seed = lookup_ema_at_step(parent_ema_x, parent_ema_y, f_step)
		fork_ema_last, fork_loss_max_x = compute_ema_series(
			f_loss.x,
			f_loss.y,
			x_shift,
			seed,
			fork_ema_x,
			fork_ema_y
		)
	else
		if cur_fls > 0 then
			state.set("fork_loss_start", 0)
			settle_frames = math.max(settle_frames, 3)
		end
		table.clear(fork_ema_x)
		table.clear(fork_ema_y)
		fork_ema_last = -1.0
		fork_loss_max_x = 0.0
	end
end

local function fmt_norm(v: number): string
	if v >= 100.0 then
		return string.format("%.1f", v)
	end
	return string.format("%.2f", v)
end

local function draw_clamped_text(
	x: number,
	y: number,
	txt: string,
	col: number,
	mono: boolean,
	min_x: number,
	max_x: number
): ()
	local tw, _ = canvas.text_size(txt, mono)
	local cx = math.clamp(x, min_x, math.max(min_x, max_x - tw))
	canvas.text(cx, y, txt, col, mono)
end

local function fit_text_width(txt: string, mono: boolean, max_w: number): string
	if max_w <= 12.0 then
		return ""
	end
	local tw = ui.text_width(txt, mono)
	if tw <= max_w then
		return txt
	end
	local n = #txt
	local lo = 0
	local hi = n
	while lo < hi do
		local mid = math.floor((lo + hi + 1) * 0.5)
		local cand = string.sub(txt, 1, mid) .. "..."
		local cw = ui.text_width(cand, mono)
		if cw <= max_w then
			lo = mid
		else
			hi = mid - 1
		end
	end
	if lo <= 0 then
		return ""
	end
	return string.sub(txt, 1, lo) .. "..."
end

local function set_step_all(target_step: number): ()
	local clamped = math.max(0, math.floor(target_step + 0.5))
	if #merged_steps > 0 then
		local idx = lookup_step_index(merged_steps, clamped)
		clamped = merged_steps[idx + 1] or clamped
	end
	local max_avail = if #merged_steps > 0 then merged_steps[#merged_steps] else clamped
	local f_step = detected_fork_step()
	local is_latest = #merged_steps > 0 and clamped >= max_avail

	if is_latest then
		state.set("selected_step", -1)
	else
		state.set("selected_step", clamped)
	end

	if #parent_sample_steps > 0 then
		local pi = if is_latest then -1 else lookup_step_index(parent_sample_steps, clamped)
		state.set("parent_sample_idx", pi)
		last_want_p_idx = pi
	end
	if #fork_sample_steps > 0 then
		local fi = if is_latest
			then -1
			elseif clamped >= f_step then lookup_step_index(fork_sample_steps, clamped)
			else 0
		state.set("fork_sample_idx", fi)
		last_want_f_idx = fi
	end
	settle_frames = 3
end

local function follow_latest(): ()
	state.set("selected_step", -1)
	state.set("parent_sample_idx", -1)
	state.set("fork_sample_idx", -1)
	last_want_p_idx = -1
	last_want_f_idx = -1
	settle_frames = 3
end

-- ---- Drawing sections ----

local function draw_header(
	w: number,
	h: number,
	shown_step: number,
	max_step: number,
	fork_step: number,
	has_fork: boolean,
	is_live_follow: boolean
): ()
	canvas.begin("ft_header", w, h)
	canvas.rect_filled(0.0, 0.0, w, h, COL_BG_CARD)
	canvas.line(0.0, h - 1.0, w, h - 1.0, COL_BORDER_SOFT, 1.0)

	local pad_x = 16.0
	local status_str: string
	local status_col: number
	if not has_fork then
		status_str = string.format("Step %d / %d · PRE-FORK", shown_step, max_step)
		status_col = COL_BRONZE
	elseif shown_step < fork_step then
		status_str = string.format("Step %d / %d · PRE-FORK", shown_step, max_step)
		status_col = COL_BRONZE
	elseif is_live_follow then
		status_str = string.format("Step %d / %d · LATEST", shown_step, max_step)
		status_col = COL_FORK
	else
		status_str = string.format("Step %d / %d · POST-FORK", shown_step, max_step)
		status_col = COL_FORK
	end

	local sw, sh = canvas.text_size(status_str, true)
	local pill_w = sw + 18.0
	local pill_h = sh + 8.0
	local pill_x = w - pad_x - pill_w
	local pill_y = math.floor((h - pill_h) * 0.5)
	canvas.rounded_rect_filled(pill_x, pill_y, pill_w, pill_h, 3.0, COL_BG_SUBTLE)
	canvas.rounded_rect(pill_x, pill_y, pill_w, pill_h, 3.0, status_col, 1.0)
	canvas.text(pill_x + 9.0, pill_y + 4.0, status_str, status_col, true)

	local max_left_w = math.max(120.0, pill_x - pad_x - 16.0)
	local q_txt = fit_text_width("What did the fork change in what the model draws?", false, max_left_w)
	canvas.text(pad_x, 7.0, q_txt, COL_TEXT_BRIGHT, false)

	local sub_txt = fit_text_width(
		'Prompt: "a coral reef, underwater photograph, soft light" · seed 42 · 50 steps',
		false,
		max_left_w
	)
	canvas.text(pad_x, 26.0, sub_txt, COL_TEXT_MUTED, false)

	canvas.finish()
end

local function draw_card_headers(
	w: number,
	h: number,
	lx0: number,
	lx1: number,
	rx0: number,
	rx1: number,
	shown_step: number,
	fork_step: number,
	has_fork: boolean,
	parent_norm: number?,
	fork_norm: number?
): ()
	local inp = canvas.begin("ft_card_headers", w, h)
	canvas.rect_filled(0.0, 0.0, w, h, COL_STAGE_DEEP)

	local lw = math.max(120.0, lx1 - lx0)
	local rw = math.max(120.0, rx1 - rx0)
	local top_y = 6.0
	local bar_h = h - 10.0

	-- Left card header: Parent
	canvas.rect_filled(lx0, top_y, 3.0, bar_h, COL_PARENT)
	local p_prefix = "LoRA ‖ΔW‖_F = "
	local p_val_txt = if parent_norm ~= nil then fmt_norm(parent_norm) else "--"
	local p_pw, _ = canvas.text_size(p_prefix, true)
	local p_vw, _ = canvas.text_size(p_val_txt, true)
	local p_total_w = p_pw + p_vw
	local p_left_max = math.max(0.0, lw - p_total_w - 22.0)
	local p_title = fit_text_width("Parent · finetune-1 · lr = 1e-4", false, p_left_max)
	if #p_title > 0 then
		canvas.text(lx0 + 10.0, top_y + 2.0, p_title, COL_TEXT_BRIGHT, false)
	end
	canvas.text(lx1 - p_total_w, top_y + 3.0, p_prefix, COL_TEXT_MUTED, true)
	canvas.text(lx1 - p_vw, top_y + 3.0, p_val_txt, COL_PARENT_TEXT, true)

	-- Right card header: Fork
	local post_fork = has_fork and shown_step >= fork_step
	local accent = if post_fork then COL_FORK else COL_BRONZE
	canvas.rect_filled(rx0, top_y, 3.0, bar_h, accent)

	if not has_fork then
		-- Inline fork button when finetune-2 has not started yet
		local btn_label = string.format("Fork at Step %d (lr = 1e-3)", DEFAULT_FORK_STEP)
		local bw, bh = canvas.text_size(btn_label, false)
		local btn_w = bw + 20.0
		local btn_h = bh + 8.0
		local btn_x = rx1 - btn_w
		local btn_y = math.max(2.0, math.floor((h - btn_h) * 0.5))
		local btn_hov = inp.hovered and inp.x >= btn_x and inp.x <= btn_x + btn_w and inp.y >= btn_y and inp.y <= btn_y + btn_h

		local wait_txt = fit_text_width(
			if fork_requested then "Fork · starting finetune-2..." else "Fork · waiting for finetune-2",
			false,
			math.max(0.0, btn_x - rx0 - 18.0)
		)
		if #wait_txt > 0 then
			canvas.text(rx0 + 10.0, top_y + 2.0, wait_txt, COL_TEXT_MUTED, false)
		end

		local btn_bg = if btn_hov then COL_BRONZE_FILL else COL_BG_SUBTLE
		canvas.rounded_rect_filled(btn_x, btn_y, btn_w, btn_h, 3.0, btn_bg)
		canvas.rounded_rect(btn_x, btn_y, btn_w, btn_h, 3.0, COL_BRONZE, if btn_hov then 1.5 else 1.0)
		canvas.text(btn_x + 10.0, btn_y + 4.0, btn_label, COL_BRONZE_TEXT, false)

		if inp.clicked and btn_hov and not fork_requested then
			fork_requested = true
			cmd.run("run.fork", {
				run = "finetune-1",
				id = "finetune-2",
				step = DEFAULT_FORK_STEP,
				params = {
					{ name = "lr", value = 1e-3 },
				},
			})
		end
	elseif not post_fork then
		local r_right_txt = string.format("Shared baseline (< step %d)", fork_step)
		local rrw, _ = canvas.text_size(r_right_txt, true)
		local r_left_max = math.max(0.0, rw - rrw - 22.0)
		local r_title = fit_text_width(
			string.format("Fork · finetune-2 · lr = 1e-3 (from step %d)", fork_step),
			false,
			r_left_max
		)
		if #r_title > 0 then
			canvas.text(rx0 + 10.0, top_y + 2.0, r_title, COL_TEXT_MUTED, false)
		end
		canvas.text(rx1 - rrw, top_y + 3.0, r_right_txt, COL_BRONZE_TEXT, true)
	else
		local f_prefix = "LoRA ‖ΔW‖_F = "
		local f_val_txt: string
		if fork_norm ~= nil and parent_norm ~= nil and parent_norm > 0.05 then
			local ratio = fork_norm / parent_norm
			f_val_txt = string.format("%s (%.2f×)", fmt_norm(fork_norm), ratio)
		elseif fork_norm ~= nil then
			f_val_txt = fmt_norm(fork_norm)
		else
			f_val_txt = "--"
		end
		local f_pw, _ = canvas.text_size(f_prefix, true)
		local f_vw, _ = canvas.text_size(f_val_txt, true)
		local f_total_w = f_pw + f_vw
		local r_left_max = math.max(0.0, rw - f_total_w - 22.0)
		local r_title = fit_text_width(
			string.format("Fork · finetune-2 · lr = 1e-3 (from step %d)", fork_step),
			false,
			r_left_max
		)
		if #r_title > 0 then
			canvas.text(rx0 + 10.0, top_y + 2.0, r_title, COL_TEXT_BRIGHT, false)
		end
		canvas.text(rx1 - f_total_w, top_y + 3.0, f_prefix, COL_TEXT_MUTED, true)
		canvas.text(rx1 - f_vw, top_y + 3.0, f_val_txt, COL_FORK_TEXT, true)
	end

	canvas.finish()
end

local function draw_bezel_and_frame(x0: number, y0: number, x1: number, y1: number, border_col: number, thickness: number): ()
	-- 4-sided mask in stage clear color hides any sub-pixel disc overhang along outer rim.
	local mask = 8.0
	local cw = x1 - x0
	local ch = y1 - y0
	scene.draw_rect_filled(x0 - mask, y0 - mask, cw + mask * 2.0, mask, COL_STAGE_DEEP)
	scene.draw_rect_filled(x0 - mask, y1, cw + mask * 2.0, mask, COL_STAGE_DEEP)
	scene.draw_rect_filled(x0 - mask, y0, mask, ch, COL_STAGE_DEEP)
	scene.draw_rect_filled(x1, y0, mask, ch, COL_STAGE_DEEP)
	scene.draw_rect(x0, y0, cw, ch, border_col, thickness)
end

local function draw_synced_crosshair(
	x0: number,
	y0: number,
	side: number,
	u: number,
	v: number,
	show_badge: boolean
): ()
	local cx = x0 + u * side
	local cy = y0 + v * side
	local arm = 12.0
	local gap = 5.0

	-- Horizontal ticks
	local hx0 = math.max(x0 + 2.0, cx - arm)
	local hx1 = math.max(x0 + 2.0, cx - gap)
	local hx2 = math.min(x0 + side - 2.0, cx + gap)
	local hx3 = math.min(x0 + side - 2.0, cx + arm)
	if hx1 > hx0 then
		scene.draw_line(hx0, cy, hx1, cy, COL_CROSS_SHADOW, 3.0)
		scene.draw_line(hx0, cy, hx1, cy, COL_CROSS_INK, 1.2)
	end
	if hx3 > hx2 then
		scene.draw_line(hx2, cy, hx3, cy, COL_CROSS_SHADOW, 3.0)
		scene.draw_line(hx2, cy, hx3, cy, COL_CROSS_INK, 1.2)
	end

	-- Vertical ticks
	local vy0 = math.max(y0 + 2.0, cy - arm)
	local vy1 = math.max(y0 + 2.0, cy - gap)
	local vy2 = math.min(y0 + side - 2.0, cy + gap)
	local vy3 = math.min(y0 + side - 2.0, cy + arm)
	if vy1 > vy0 then
		scene.draw_line(cx, vy0, cx, vy1, COL_CROSS_SHADOW, 3.0)
		scene.draw_line(cx, vy0, cx, vy1, COL_CROSS_INK, 1.2)
	end
	if vy3 > vy2 then
		scene.draw_line(cx, vy2, cx, vy3, COL_CROSS_SHADOW, 3.0)
		scene.draw_line(cx, vy2, cx, vy3, COL_CROSS_INK, 1.2)
	end

	scene.draw_circle(cx, cy, 4.5, COL_CROSS_SHADOW, 2.5)
	scene.draw_circle(cx, cy, 4.5, COL_BRONZE, 1.2)

	if show_badge then
		local px = math.clamp(math.floor(u * 255.0 + 0.5), 0, 255)
		local py = math.clamp(math.floor(v * 255.0 + 0.5), 0, 255)
		local txt = string.format("px %d, %d", px, py)
		local tw = ui.text_width(txt, true)
		local bw = tw + 12.0
		local bh = ui.text_line_height() + 6.0
		local bx = x0 + side - bw - 8.0
		local by = y0 + side - bh - 8.0
		scene.draw_rect_filled(bx, by, bw, bh, COL_BG_PILL)
		scene.draw_rect(bx, by, bw, bh, COL_BORDER, 1.0)
		scene.draw_text(bx + 6.0, by + 3.0, txt, COL_TEXT_ATTN, true)
	end
end

local function draw_scrubber(
	w: number,
	h: number,
	track_x0: number,
	track_x1: number,
	shown_step: number,
	max_step: number,
	fork_step: number,
	has_fork: boolean,
	is_live_follow: boolean
): ()
	local inp = canvas.begin("ft_scrubber", w, h)
	canvas.rect_filled(0.0, 0.0, w, h, COL_BG_CARD)
	canvas.line(0.0, 0.0, w, 0.0, COL_BORDER_SOFT, 1.0)

	local span = math.max(1.0, track_x1 - track_x0)
	local denom = math.max(1.0, max_step)
	local track_y = 40.0

	-- Top row: step summary left + Follow Latest button right (when held on earlier step).
	local p_idx = lookup_step_index(parent_sample_steps, shown_step)
	local p_shown_step = if p_idx >= 0 then parent_sample_steps[p_idx + 1] else shown_step
	local summary: string
	if has_fork and shown_step >= fork_step then
		local f_idx = lookup_step_index(fork_sample_steps, shown_step)
		local f_shown_step = if f_idx >= 0 then fork_sample_steps[f_idx + 1] else shown_step
		summary = string.format(
			"Step %d · Parent sample %d / %d (step %d) · Fork sample %d / %d (step %d)",
			shown_step,
			math.max(1, p_idx + 1),
			math.max(1, #parent_sample_steps),
			p_shown_step,
			math.max(1, f_idx + 1),
			math.max(1, #fork_sample_steps),
			f_shown_step
		)
	else
		summary = string.format(
			"Step %d · Parent sample %d / %d (step %d) · Shared pre-fork trajectory",
			shown_step,
			math.max(1, p_idx + 1),
			math.max(1, #parent_sample_steps),
			p_shown_step
		)
	end

	local follow_x = track_x1
	if not is_live_follow then
		local fl_lbl = "Follow Latest"
		local fw, fh = canvas.text_size(fl_lbl, false)
		local pill_w = fw + 18.0
		local pill_h = fh + 6.0
		local px = track_x1 - pill_w
		local py = 6.0
		follow_x = px - 12.0
		local fl_hov = inp.hovered and inp.x >= px and inp.x <= px + pill_w and inp.y >= py and inp.y <= py + pill_h
		canvas.rounded_rect_filled(px, py, pill_w, pill_h, 3.0, if fl_hov then COL_BRONZE_FILL else COL_BG_SUBTLE)
		canvas.rounded_rect(px, py, pill_w, pill_h, 3.0, COL_BRONZE, if fl_hov then 1.4 else 1.0)
		canvas.text(px + 9.0, py + 3.0, fl_lbl, COL_BRONZE, false)
		if inp.clicked and fl_hov then
			follow_latest()
		end
	end

	local fitted_sum = fit_text_width(summary, false, math.max(120.0, follow_x - track_x0))
	canvas.text(track_x0, 9.0, fitted_sum, COL_TEXT_ATTN, false)

	-- Track background
	canvas.rounded_rect_filled(track_x0, track_y - 3.0, span, 6.0, 3.0, COL_TRACK_BG)

	-- Filled progress bar: parent blue up to fork_step, fork teal after fork_step.
	local cur_t = math.clamp(shown_step / denom, 0.0, 1.0)
	local fork_t = math.clamp(fork_step / denom, 0.0, 1.0)
	local cur_x = track_x0 + cur_t * span
	local fork_x = track_x0 + fork_t * span

	if cur_x > track_x0 + 1.0 then
		if has_fork and shown_step > fork_step then
			local blue_end = math.max(track_x0, math.min(cur_x, fork_x))
			if blue_end > track_x0 + 1.0 then
				canvas.rounded_rect_filled(track_x0, track_y - 3.0, blue_end - track_x0, 6.0, 3.0, COL_PARENT)
			end
			canvas.rounded_rect_filled(blue_end, track_y - 3.0, cur_x - blue_end, 6.0, 3.0, COL_FORK)
		else
			canvas.rounded_rect_filled(track_x0, track_y - 3.0, cur_x - track_x0, 6.0, 3.0, COL_PARENT)
		end
	end

	-- Sample step tick dots along the track
	for i = 1, #merged_steps do
		local st = merged_steps[i]
		local tx = track_x0 + math.clamp(st / denom, 0.0, 1.0) * span
		local is_f = has_fork and st >= fork_step
		local dot_col = if st <= shown_step then COL_TEXT_BRIGHT else (if is_f then COL_FORK_SOFT else COL_BORDER)
		canvas.circle_filled(tx, track_y, 2.0, dot_col)
	end

	-- Bronze fork boundary vertical tick + compact "fork <step>" badge
	canvas.line(fork_x, track_y - 11.0, fork_x, track_y + 11.0, COL_BRONZE, 2.0)
	local fork_badge = string.format("fork %d", fork_step)
	local fbw, fbh = canvas.text_size(fork_badge, true)
	local fbx = math.clamp(fork_x - fbw * 0.5, track_x0 + 36.0, track_x1 - fbw - 42.0)
	local fby = track_y + 12.0
	canvas.rounded_rect_filled(fbx - 5.0, fby - 1.0, fbw + 10.0, fbh + 3.0, 2.5, COL_BRONZE_FILL)
	canvas.rounded_rect(fbx - 5.0, fby - 1.0, fbw + 10.0, fbh + 3.0, 2.5, COL_BRONZE, 1.0)
	canvas.text(fbx, fby + 0.5, fork_badge, COL_BRONZE, true)

	-- End & midpoint step axis labels (skip mid label if close to fork badge to guarantee zero overlap).
	local lbl_y = track_y + 13.0
	canvas.text(track_x0, lbl_y, "0", COL_TEXT_FAINT, true)
	local end_lbl = string.format("%d", max_step)
	local end_w, _ = canvas.text_size(end_lbl, true)
	canvas.text(track_x1 - end_w, lbl_y, end_lbl, COL_TEXT_FAINT, true)

	local mid_step = math.floor(max_step * 0.5 + 0.5)
	local mid_lbl = string.format("%d", mid_step)
	local mid_w, _ = canvas.text_size(mid_lbl, true)
	local mid_x = track_x0 + 0.5 * span - mid_w * 0.5
	if (mid_x + mid_w + 10.0 < fbx - 5.0) or (mid_x > fbx + fbw + 15.0) then
		canvas.text(mid_x, lbl_y, mid_lbl, COL_TEXT_FAINT, true)
	end

	-- Scrub thumb
	local thumb_col = if has_fork and shown_step >= fork_step then COL_FORK else COL_BRONZE
	if scrub_dragging then
		canvas.circle_filled(cur_x, track_y, 10.0, theme.with_alpha(thumb_col, 70))
	end
	canvas.circle_filled(cur_x, track_y, 6.5, COL_TEXT_BRIGHT)
	canvas.circle(cur_x, track_y, 6.5, thumb_col, 2.0)

	-- Continuous click & drag scrubbing
	local in_track = inp.y >= track_y - 16.0 and inp.y <= h and inp.x >= track_x0 - 12.0 and inp.x <= track_x1 + 12.0
	if inp.pressed and in_track then
		scrub_dragging = true
	end
	if not inp.down then
		scrub_dragging = false
	end
	if scrub_dragging or (inp.clicked and in_track) then
		local t = math.clamp((inp.x - track_x0) / span, 0.0, 1.0)
		set_step_all(t * denom)
	end

	canvas.finish()
end

local function draw_loss_sparkline(
	w: number,
	h: number,
	track_x0: number,
	track_x1: number,
	shown_step: number,
	max_step: number,
	fork_step: number,
	has_fork: boolean
): ()
	local inp = canvas.begin("ft_loss_strip", w, h)
	canvas.rect_filled(0.0, 0.0, w, h, COL_BG_CARD)
	canvas.line(0.0, 0.0, w, 0.0, COL_BORDER_SOFT, 1.0)

	-- Compact header readout
	local p_val = lookup_ema_at_step(parent_ema_x, parent_ema_y, shown_step)
	local f_val = if has_fork and shown_step >= fork_step
		then lookup_ema_at_step(fork_ema_x, fork_ema_y, shown_step)
		else nil

	local readout: string
	if p_val ~= nil and f_val ~= nil then
		readout = string.format("EMA α = 0.03 · Parent %.2f · Fork %.2f", p_val, f_val)
	elseif p_val ~= nil then
		readout = string.format("EMA α = 0.03 · Parent %.2f", p_val)
	else
		readout = "Waiting for loss"
	end
	local rw, _ = canvas.text_size(readout, true)
	local title_max = math.max(120.0, (track_x1 - rw) - track_x0 - 16.0)
	local title_txt = fit_text_width(
		"Smoothed MSE loss (flat and noise-dominated across both runs)",
		false,
		title_max
	)
	canvas.text(track_x0, 6.0, title_txt, COL_TEXT_FAINT, false)
	canvas.text(track_x1 - rw, 6.0, readout, COL_TEXT_MUTED, true)

	-- Sparkline plot box aligned horizontally with scrub track above
	local plot_y0 = 25.0
	local plot_y1 = math.max(plot_y0 + 28.0, h - 10.0)
	local plot_h = plot_y1 - plot_y0
	local span = math.max(1.0, track_x1 - track_x0)
	local denom = math.max(1.0, max_step)

	canvas.rect_filled(track_x0, plot_y0, span, plot_h, COL_STAGE_DEEP)
	canvas.rect(track_x0, plot_y0, span, plot_h, COL_BORDER_SOFT, 1.0)

	-- Horizontal grid & quiet Y ticks (0.50, 0.25, 0.00)
	local y_mid = plot_y0 + plot_h * 0.5
	canvas.line(track_x0 + 1.0, y_mid, track_x1 - 1.0, y_mid, COL_GRID, 1.0)

	local tick_r = track_x0 - 6.0
	if tick_r >= 32.0 then
		local t_top = "0.50"
		local t_mid = "0.25"
		local t_bot = "0.00"
		local tw0, th0 = canvas.text_size(t_top, true)
		canvas.text(math.max(4.0, tick_r - tw0), plot_y0 - 2.0, t_top, COL_TEXT_FAINT, true)
		local tw1, _ = canvas.text_size(t_mid, true)
		canvas.text(math.max(4.0, tick_r - tw1), y_mid - th0 * 0.5, t_mid, COL_TEXT_FAINT, true)
		local tw2, _ = canvas.text_size(t_bot, true)
		canvas.text(math.max(4.0, tick_r - tw2), plot_y1 - th0 + 1.0, t_bot, COL_TEXT_FAINT, true)
	end

	-- Dashed bronze vertical fork line
	local fork_x = track_x0 + math.clamp(fork_step / denom, 0.0, 1.0) * span
	local dash = 4.0
	local dy = plot_y0 + 2.0
	while dy < plot_y1 - 2.0 do
		local y_end = math.min(plot_y1 - 2.0, dy + dash)
		canvas.line(fork_x, dy, fork_x, y_end, COL_BRONZE_DIM, 1.2)
		dy += dash * 2.0
	end

	-- Helper to draw an EMA curve inside [plot_y0, plot_y1] for y in [0, LOSS_Y_MAX]
	local function draw_trace(xs: { number }, ys: { number }, col: number, thickness: number): ()
		local n = math.min(#xs, #ys)
		if n < 2 then
			return
		end
		local prev_x = track_x0 + math.clamp((xs[1] or 0.0) / denom, 0.0, 1.0) * span
		local prev_y = plot_y1 - math.clamp((ys[1] or 0.0) / LOSS_Y_MAX, 0.0, 1.0) * plot_h
		for i = 2, n do
			local nx = track_x0 + math.clamp((xs[i] or 0.0) / denom, 0.0, 1.0) * span
			local ny = plot_y1 - math.clamp((ys[i] or 0.0) / LOSS_Y_MAX, 0.0, 1.0) * plot_h
			canvas.line(prev_x, prev_y, nx, ny, col, thickness)
			prev_x = nx
			prev_y = ny
		end
	end

	draw_trace(parent_ema_x, parent_ema_y, COL_PARENT, 1.6)
	if has_fork and #fork_ema_x >= 2 then
		draw_trace(fork_ema_x, fork_ema_y, COL_FORK, 1.8)
	end

	-- Current selected_step cursor line + active dots
	local cur_x = track_x0 + math.clamp(shown_step / denom, 0.0, 1.0) * span
	canvas.line(cur_x, plot_y0 + 1.0, cur_x, plot_y1 - 1.0, theme.with_alpha(COL_TEXT_BRIGHT, 165), 1.2)
	if p_val ~= nil then
		local py = plot_y1 - math.clamp(p_val / LOSS_Y_MAX, 0.0, 1.0) * plot_h
		canvas.circle_filled(cur_x, py, 3.0, COL_PARENT)
	end
	if f_val ~= nil then
		local fy = plot_y1 - math.clamp(f_val / LOSS_Y_MAX, 0.0, 1.0) * plot_h
		canvas.circle_filled(cur_x, fy, 3.0, COL_FORK)
	end

	-- Allow clicking/dragging directly on the loss sparkline to scrub the same shared step
	local in_plot = inp.x >= track_x0 and inp.x <= track_x1 and inp.y >= plot_y0 and inp.y <= plot_y1
	if inp.pressed and in_plot then
		loss_dragging = true
	end
	if not inp.down then
		loss_dragging = false
	end
	if loss_dragging or (inp.clicked and in_plot) then
		local t = math.clamp((inp.x - track_x0) / span, 0.0, 1.0)
		set_step_all(t * denom)
	end

	canvas.finish()
end

-- ---- Main draw callback ----

return {
	draw = function(ctx: UiContext): ()
		init_point_grid()

		local raw_sel = state.get("selected_step")
		local sel_step = if type(raw_sel) == "number" and is_finite(raw_sel) then math.floor(raw_sel + 0.5) else -1
		local raw_pi = state.get("parent_sample_idx")
		local cur_pi = if type(raw_pi) == "number" and is_finite(raw_pi) then math.floor(raw_pi + 0.5) else -1
		local raw_fi = state.get("fork_sample_idx")
		local cur_fi = if type(raw_fi) == "number" and is_finite(raw_fi) then math.floor(raw_fi + 0.5) else -1
		local raw_fls_top = state.get("fork_loss_start")
		local cur_fls_top = if type(raw_fls_top) == "number" and is_finite(raw_fls_top)
			then math.max(0, math.floor(raw_fls_top + 0.5))
			else 0

		if sel_step ~= last_selected_step then
			last_selected_step = sel_step
			settle_frames = 3
		end
		if cur_fls_top ~= last_fork_loss_start then
			last_fork_loss_start = cur_fls_top
			settle_frames = math.max(settle_frames, 3)
		end

		-- Refresh metadata (steps, norms, smoothed loss) on first frame, step changes, or periodic live poll.
		local need_meta = (#parent_sample_steps == 0)
			or (settle_frames > 0)
			or ((ctx.frame - last_meta_poll_frame) >= 12)
		if need_meta then
			last_meta_poll_frame = ctx.frame
			refresh_metadata()
		end

		local has_fork = (#fork_sample_steps > 0) or (#fork_norm_steps > 0)
		local fork_step = detected_fork_step()
		local max_sample_step = if #merged_steps > 0 then merged_steps[#merged_steps] else 0
		local max_step = math.max(
			1,
			max_sample_step,
			math.floor(parent_loss_max_x + 0.5),
			math.floor(fork_loss_max_x + 0.5),
			if #parent_norm_steps > 0 then parent_norm_steps[#parent_norm_steps] else 0,
			if #fork_norm_steps > 0 then fork_norm_steps[#fork_norm_steps] else 0
		)

		local is_live_follow = sel_step < 0
		local shown_step = if is_live_follow then max_sample_step else math.clamp(sel_step, 0, max_step)

		-- Keep sliced sample indices locked to shown_step (handling external state.set("selected_step", ...)).
		local want_p_idx = -1
		if #parent_sample_steps > 0 then
			want_p_idx = if is_live_follow then -1 else lookup_step_index(parent_sample_steps, shown_step)
		end
		local want_f_idx = -1
		if #fork_sample_steps > 0 then
			if is_live_follow then
				want_f_idx = -1
			elseif shown_step >= fork_step then
				want_f_idx = lookup_step_index(fork_sample_steps, shown_step)
			else
				want_f_idx = 0
			end
		end

		if #parent_sample_steps > 0 and want_p_idx ~= cur_pi and want_p_idx ~= last_want_p_idx then
			state.set("parent_sample_idx", want_p_idx)
			last_want_p_idx = want_p_idx
			settle_frames = 3
		end
		if #fork_sample_steps > 0 and want_f_idx ~= cur_fi and want_f_idx ~= last_want_f_idx then
			state.set("fork_sample_idx", want_f_idx)
			last_want_f_idx = want_f_idx
			settle_frames = 3
		end

		-- Refresh image pixels only when needed (first load, after scrub/settle, or live update).
		local post_fork = has_fork and shown_step >= fork_step
		local need_imgs = (not has_parent_pixels)
			or (post_fork and not has_fork_pixels)
			or (settle_frames > 0)
			or (is_live_follow and (ctx.frame - last_img_poll_frame) >= 15)

		if need_imgs then
			if settle_frames > 0 then
				settle_frames -= 1
			end
			last_img_poll_frame = ctx.frame

			local pt = sources.tensor("parent_sample")
			if pt ~= nil then
				pack_parent_tensor(pt)
			end
			if post_fork then
				local ft = sources.tensor("fork_sample")
				if ft ~= nil then
					pack_fork_tensor(ft)
				else
					write_right_prefork_from_parent()
				end
			else
				write_right_prefork_from_parent()
			end
		elseif not post_fork then
			write_right_prefork_from_parent()
		end

		-- Compute responsive single-panel layout (~70% hero samples, ~13% subordinate loss).
		local avail_w, avail_h = ui.avail_size()
		local w = math.max(480.0, avail_w)
		local h = math.max(360.0, avail_h)

		local header_h = 46.0
		local card_hdr_h = 30.0
		local scrub_h = 74.0
		local loss_h = math.clamp(math.floor(h * 0.13), 86.0, 114.0)
		local hero_h = math.max(200.0, h - header_h - card_hdr_h - scrub_h - loss_h)

		-- Precompute exact hero camera framing so card headers align pixel-for-pixel with images.
		-- World extent: X in [-1.0425, +1.0425] (width 2.085), Y in [-0.5, +0.5] (height 1.0).
		local aspect = w / math.max(1.0, hero_h)
		local half_h_y = 0.518
		local half_h_x = (1.10 / math.max(0.5, aspect))
		local half_h = math.max(half_h_y, half_h_x)
		local px_per_world = hero_h / (2.0 * half_h)

		local card_lx0 = w * 0.5 + LEFT_X0 * px_per_world
		local card_lx1 = w * 0.5 + LEFT_X1 * px_per_world
		local card_rx0 = w * 0.5 + RIGHT_X0 * px_per_world
		local card_rx1 = w * 0.5 + RIGHT_X1 * px_per_world

		-- Align scrub track & loss sparkline horizontally with the paired hero cards (with room for Y ticks).
		local track_x0 = math.max(52.0, math.min(card_lx0, w * 0.18))
		local track_x1 = math.min(w - 24.0, math.max(card_rx1, w * 0.82))

		local parent_norm, _ = lookup_norm_at_step(parent_norm_steps, parent_norm_totals, shown_step)
		local fork_norm: number? = nil
		if post_fork then
			fork_norm, _ = lookup_norm_at_step(fork_norm_steps, fork_norm_totals, shown_step)
		end

		-- 1. Top question & prompt header
		ui.set_cursor_pos(0.0, 0.0)
		draw_header(w, header_h, shown_step, max_step, fork_step, has_fork, is_live_follow)

		-- 2. Paired card header row (run names + LoRA update ||dW||_F supporting numbers)
		ui.set_cursor_pos(0.0, header_h)
		draw_card_headers(
			w,
			card_hdr_h,
			card_lx0,
			card_lx1,
			card_rx0,
			card_rx1,
			shown_step,
			fork_step,
			has_fork,
			parent_norm,
			fork_norm
		)

		-- 3. Shared step scrubber (drawn before scene.finish so scrub state writes flush same-frame)
		local scrub_y = header_h + card_hdr_h + hero_h
		ui.set_cursor_pos(0.0, scrub_y)
		draw_scrubber(w, scrub_h, track_x0, track_x1, shown_step, max_step, fork_step, has_fork, is_live_follow)

		-- 4. Subordinate smoothed loss sparkline (~13% strip at bottom)
		ui.set_cursor_pos(0.0, scrub_y + scrub_h)
		draw_loss_sparkline(w, loss_h, track_x0, track_x1, shown_step, max_step, fork_step, has_fork)

		-- 5. Hero side-by-side paired samples GPU viewport
		ui.set_cursor_pos(0.0, header_h + card_hdr_h)
		if scene.begin("ft_samples_vp", w, hero_h, {
			camera = "pan_zoom",
			interactive = false,
			lock_view = true,
			center_x = 0.0,
			center_y = 0.0,
			half_height = half_h,
			axes = false,
			scale_bar = false,
		}) then
			local lx0, ly0 = scene.world_to_pixels(LEFT_X0, CARD_Y_TOP, 0.0)
			local lx1, ly1 = scene.world_to_pixels(LEFT_X1, CARD_Y_BOT, 0.0)
			local rx0, ry0 = scene.world_to_pixels(RIGHT_X0, CARD_Y_TOP, 0.0)
			local rx1, ry1 = scene.world_to_pixels(RIGHT_X1, CARD_Y_BOT, 0.0)
			local side_px = math.max(16.0, math.abs(lx1 - lx0))

			if has_parent_pixels then
				scene.points("paired_samples", {
					xs = pts_xs,
					ys = pts_ys,
					colors = pts_cols,
					radii = pts_radii,
				})
			else
				scene.draw_rect_filled(lx0, ly0, side_px, side_px, COL_BG_SUBTLE)
				scene.draw_rect_filled(rx0, ry0, side_px, side_px, COL_BG_SUBTLE)
				local msg = fit_text_width("Waiting for fine-tune samples...", false, math.max(40.0, side_px - 24.0))
				local mw = ui.text_width(msg, false)
				scene.draw_text(lx0 + (side_px - mw) * 0.5, ly0 + side_px * 0.5 - 7.0, msg, COL_TEXT_FAINT, false)
				scene.draw_text(rx0 + (side_px - mw) * 0.5, ry0 + side_px * 0.5 - 7.0, msg, COL_TEXT_FAINT, false)
			end

			-- Crisp bezel masks & semantic accent frames
			draw_bezel_and_frame(lx0, ly0, lx1, ly1, COL_PARENT, 2.0)
			local right_border = if post_fork then COL_FORK else COL_BRONZE
			draw_bezel_and_frame(rx0, ry0, rx1, ry1, right_border, if post_fork then 2.0 else 1.6)

			-- Subtle bottom overlay pill on right card when scrubbed before the fork
			if has_parent_pixels and not post_fork then
				local raw_note = if has_fork
					then string.format("Shared pre-fork baseline · fork starts at step %d", fork_step)
					else "Shared pre-fork parent weights · waiting for fork"
				local note = fit_text_width(raw_note, false, math.max(40.0, side_px - 36.0))
				local nw = ui.text_width(note, false)
				local pill_w = math.min(side_px - 20.0, nw + 20.0)
				local pill_h = ui.text_line_height() + 10.0
				local px = rx0 + (side_px - pill_w) * 0.5
				local py = ry1 - pill_h - 12.0
				scene.draw_rect_filled(px, py, pill_w, pill_h, COL_BG_PILL)
				scene.draw_rect(px, py, pill_w, pill_h, COL_BRONZE, 1.0)
				scene.draw_text(px + (pill_w - nw) * 0.5, py + 5.0, note, COL_BRONZE, false)
			end

			-- Synced (u, v) hover crosshair across both images
			local inp = scene.input()
			if has_parent_pixels and inp.hovered then
				local in_left = inp.x >= lx0 and inp.x <= lx1 and inp.y >= ly0 and inp.y <= ly1
				local in_right = inp.x >= rx0 and inp.x <= rx1 and inp.y >= ry0 and inp.y <= ry1
				if in_left or in_right then
					local u = if in_left
						then math.clamp((inp.x - lx0) / side_px, 0.0, 1.0)
						else math.clamp((inp.x - rx0) / side_px, 0.0, 1.0)
					local v = if in_left
						then math.clamp((inp.y - ly0) / side_px, 0.0, 1.0)
						else math.clamp((inp.y - ry0) / side_px, 0.0, 1.0)
					draw_synced_crosshair(lx0, ly0, side_px, u, v, in_left)
					draw_synced_crosshair(rx0, ry0, side_px, u, v, in_right)
				end
			end

			scene.finish()
		end
	end,
}
