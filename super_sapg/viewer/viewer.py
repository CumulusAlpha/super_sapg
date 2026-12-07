"""Interactive Viser viewer orchestration, GUI tabs, and real-time playback loop."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import html
from pathlib import Path
import re
import signal
from threading import Event, Lock
import time
import traceback
from typing import Any, Callable, Deque, List, Optional, Tuple

import torch
import viser

from .panels import RewardBarPanel, ViserTermPlotter
from .playback import METRICS, REWARDS, TASK_METRICS, WM_METRICS, Playback
from .policy import EMA, LIVE
from .scene import CAMERAS, DEBUG, GROUPS, SceneFrame, SceneOptions, ViserScene


@dataclass(frozen=True)
class ViewerStatus:
    paused: bool
    step_count: int
    speed_multiplier: float
    speed_label: str
    target_realtime: float
    actual_realtime: float
    smoothed_fps: float
    capped: bool
    last_error: Optional[str]


def _scan_checkpoints(ckpt_path: Path) -> List[Tuple[str, str]]:
    """Return sorted (filename, age_str) pairs for .pt checkpoints in ckpt_path.parent."""
    folder = ckpt_path.parent
    if not folder.is_dir():
        return [(ckpt_path.name, "")]
    pattern = re.compile(r"model_(\d+)\.pt$")
    entries: List[Tuple[int, float, str, str]] = []
    for p in folder.iterdir():
        if not p.is_file() or p.suffix != ".pt":
            continue
        m = pattern.match(p.name)
        mtime = p.stat().st_mtime
        sort_key = int(m.group(1)) if m else 10**12
        age_s = max(0, int(time.time() - mtime))
        if age_s >= 86400:
            age_str = f"{age_s // 86400}d ago"
        elif age_s >= 3600:
            age_str = f"{age_s // 3600}h ago"
        elif age_s >= 60:
            age_str = f"{age_s // 60}m ago"
        else:
            age_str = f"{age_s}s ago"
        entries.append((sort_key, mtime, p.name, age_str))
    entries.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(name, age) for _, _, name, age in entries] or [(ckpt_path.name, "")]


class SapgViserViewer:
    """Interactive Viser viewer with real-time budget stepping and full GUI controls."""

    SPEED_MULTIPLIERS = [1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0]

    def __init__(self, env: Any, checkpoint: Path, play_cfg: Any) -> None:
        self.env = env
        self.play_cfg = play_cfg
        self.playback = Playback(env, Path(checkpoint).resolve(), play_cfg)

        self.frame_rate = float(play_cfg.frame_rate)
        self.frame_time = 1.0 / self.frame_rate
        self.step_dt = float(env.control_freq_inv * env.dt)

        self._is_paused = bool(play_cfg.start_paused)
        self._last_error: Optional[str] = None
        self._interrupted = False

        self._speed_index = self.SPEED_MULTIPLIERS.index(1.0)
        self._time_multiplier = self.SPEED_MULTIPLIERS[self._speed_index]
        self._sim_budget = 0.0
        self._time_until_next_render = 0.0
        self._last_tick_time = 0.0
        self._was_capped = False

        self._stats_frames = 0
        self._stats_steps = 0
        self._stats_last_time = 0.0
        self._fps = 0.0
        self._sps = 0.0

        self._counter = 0
        self._needs_scene_update = True
        self._actions: Deque[Callable[[], None]] = deque()
        self._sim_lock = Lock()
        self._threadpool = ThreadPoolExecutor(max_workers=1)

        self.view = SceneOptions(
            selected=0,
            hide_others=True,
            track=False,
            fov=45.0,
            camera="Free",
            show_wm=self.playback.tracker is not None,
        )
        self.view.opacity["goal"] = float(play_cfg.goal_opacity)
        self.view.opacity["wm_hand"] = float(play_cfg.wm_opacity)
        self.view.opacity["wm_object"] = float(play_cfg.wm_opacity)
        self.view.groups["debug"] = bool(play_cfg.debug_vis)

        self.server = viser.ViserServer(
            host=str(play_cfg.host),
            port=int(play_cfg.port),
            label="Super SAPG",
        )
        sizes = (env.object_base_size * env.object_scales).detach().cpu().numpy()
        keypoints = env.object_keypoint_offsets.detach().cpu().numpy()
        volume = (env.target_volume_origin[:, None] + env.target_volume_extent).detach().cpu().numpy()
        self.scene = ViserScene(
            self.server,
            dofs=self.playback.joints,
            spacing=float(env.cfg["env"]["envSpacing"]),
            sizes=sizes,
            keypoints=keypoints,
            volume=volume,
        )

        self._prev_selected = self.view.selected
        self._build_gui()

    def _defer(self, fn: Callable[[], None]) -> None:
        self._actions.append(fn)

    def _build_gui(self) -> None:
        tabs = self.server.gui.add_tab_group()

        # ── Tab 1: Controls ───────────────────────────────────────────────
        with tabs.add_tab("Controls", icon=viser.Icon.SETTINGS):
            with self.server.gui.add_folder("Info"):
                self._status_html = self.server.gui.add_html("")

            with self.server.gui.add_folder("Simulation"):
                self._pause_button = self.server.gui.add_button(
                    "Play" if self._is_paused else "Pause",
                    icon=viser.Icon.PLAYER_PLAY if self._is_paused else viser.Icon.PLAYER_PAUSE,
                )
                self._pause_button.on_click(lambda _: self._defer(self._toggle_pause))

                step_btn = self.server.gui.add_button("Step", icon=viser.Icon.PLAYER_TRACK_NEXT)
                step_btn.on_click(lambda _: self._defer(self._single_step))

                reset_all_btn = self.server.gui.add_button("Reset Environment")
                reset_all_btn.on_click(lambda _: self._defer(lambda: self._reset_env(None, False)))

                reset_sel_btn = self.server.gui.add_button("Reset Selected Env")
                reset_sel_btn.on_click(
                    lambda _: self._defer(lambda: self._reset_env(self.view.selected, False))
                )

                resample_btn = self.server.gui.add_button("Resample Goal")
                resample_btn.on_click(
                    lambda _: self._defer(lambda: self._reset_env(self.view.selected, True))
                )

                speed_buttons = self.server.gui.add_button_group(
                    "Speed", options=["Slower", "1x", "Faster"]
                )

                @speed_buttons.on_click
                def _(event) -> None:
                    val = event.target.value
                    if val == "Slower":
                        self._defer(self._decrease_speed)
                    elif val == "1x":
                        self._defer(self._reset_speed)
                    else:
                        self._defer(self._increase_speed)

            with self.server.gui.add_folder("Policy & World Model"):
                actors = list(self.playback.policy.actors.keys())
                self._actor_dropdown = self.server.gui.add_dropdown(
                    "Policy",
                    options=actors,
                    initial_value=self.playback.actor,
                    disabled=len(actors) < 2,
                )

                @self._actor_dropdown.on_update
                def _(event) -> None:
                    val = event.target.value
                    self._defer(lambda: self._set_actor(val))

                noise_cb = self.server.gui.add_checkbox(
                    "Obs Noise", initial_value=self.playback.obs_noise
                )

                @noise_cb.on_update
                def _(event) -> None:
                    val = bool(event.target.value)
                    self._defer(lambda: setattr(self.playback, "obs_noise", val))

                has_wm = self.playback.tracker is not None
                wm_cb = self.server.gui.add_checkbox(
                    "Show WM Prediction",
                    initial_value=self.view.show_wm,
                    disabled=not has_wm,
                )

                @wm_cb.on_update
                def _(event) -> None:
                    val = bool(event.target.value)
                    self._defer(lambda: self._set_show_wm(val))

                horizon_slider = self.server.gui.add_slider(
                    "WM Horizon",
                    min=1,
                    max=32,
                    step=1,
                    initial_value=self.playback.horizon,
                    disabled=not has_wm,
                )

                @horizon_slider.on_update
                def _(event) -> None:
                    val = int(event.target.value)
                    self._defer(lambda: self._set_wm_horizon(val))

                wm_op_slider = self.server.gui.add_slider(
                    "WM Opacity",
                    min=0.05,
                    max=1.0,
                    step=0.05,
                    initial_value=self.view.opacity["wm_hand"],
                    disabled=not has_wm,
                )

                @wm_op_slider.on_update
                def _(event) -> None:
                    val = float(event.target.value)
                    self._defer(lambda: self._set_wm_opacity(val))

                reseed_btn = self.server.gui.add_button("Reseed WM Now", disabled=not has_wm)
                reseed_btn.on_click(lambda _: self._defer(self._reseed_wm))
                self._wm_controls = (wm_cb, horizon_slider, wm_op_slider, reseed_btn)

            with self.server.gui.add_folder("Scene"):
                if self.env.num_envs > 1:
                    with self.server.gui.add_folder("Environment"):
                        env_slider = self.server.gui.add_slider(
                            "Select",
                            min=0,
                            max=self.env.num_envs - 1,
                            step=1,
                            initial_value=self.view.selected,
                        )

                        @env_slider.on_update
                        def _(event) -> None:
                            val = int(event.target.value)
                            self._defer(lambda: self._select_env(val))

                        hide_cb = self.server.gui.add_checkbox(
                            "Hide others", initial_value=self.view.hide_others
                        )

                        @hide_cb.on_update
                        def _(event) -> None:
                            val = bool(event.target.value)
                            self._defer(lambda: self._set_hide_others(val))

                with self.server.gui.add_folder("Camera"):
                    track_cb = self.server.gui.add_checkbox(
                        "Track camera", initial_value=self.view.track
                    )

                    @track_cb.on_update
                    def _(event) -> None:
                        val = bool(event.target.value)
                        self._defer(lambda: self._set_track(val))

                    fov_slider = self.server.gui.add_slider(
                        "FOV (°)", min=20, max=120, step=1, initial_value=int(self.view.fov)
                    )

                    @fov_slider.on_update
                    def _(event) -> None:
                        val = float(event.target.value)
                        self._defer(lambda: self._set_fov(val))

                    cam_dropdown = self.server.gui.add_dropdown(
                        "View Preset", options=CAMERAS, initial_value=self.view.camera
                    )

                    @cam_dropdown.on_update
                    def _(event) -> None:
                        val = str(event.target.value)
                        self._defer(lambda: self._set_camera(val))

                    reset_view_btn = self.server.gui.add_button(
                        "Reset View", icon=viser.Icon.CAMERA
                    )
                    reset_view_btn.on_click(lambda _: self._defer(self._reset_camera))

                with self.server.gui.add_folder("Debug Vis", expand_by_default=False):
                    dbg_master = self.server.gui.add_checkbox(
                        "Enabled", initial_value=self.view.groups["debug"]
                    )

                    @dbg_master.on_update
                    def _(event) -> None:
                        val = bool(event.target.value)
                        self._defer(lambda: self._set_group_visible("debug", val))

                    for key, label in DEBUG:
                        cb = self.server.gui.add_checkbox(
                            label, initial_value=self.view.debug[key]
                        )

                        @cb.on_update
                        def _(event, _k=key) -> None:
                            val = bool(event.target.value)
                            self._defer(lambda: self._set_debug_visible(_k, val))

        # ── Tab 2: Rewards ────────────────────────────────────────────────
        with tabs.add_tab("Rewards", icon=viser.Icon.CHART_LINE):
            self._reward_bar = RewardBarPanel(self.server.gui, REWARDS)
            self._reward_plotter = ViserTermPlotter(
                self.server.gui, REWARDS, initially_selected=(), defer=self._defer, history_length=200
            )

        # ── Tab 3: Metrics ────────────────────────────────────────────────
        with tabs.add_tab("Metrics", icon=viser.Icon.CHART_BAR):
            self._metric_plotter = ViserTermPlotter(
                self.server.gui, METRICS, initially_selected=(), defer=self._defer, history_length=200
            )
            self._sync_available_metrics()

        # ── Tab 4: Groups ─────────────────────────────────────────────────
        with tabs.add_tab("Groups", icon=viser.Icon.LAYERS_INTERSECT):
            with self.server.gui.add_folder("Scene Groups"):
                for key, label in GROUPS:
                    cb = self.server.gui.add_checkbox(
                        label, initial_value=self.view.groups[key]
                    )

                    @cb.on_update
                    def _(event, _k=key) -> None:
                        val = bool(event.target.value)
                        self._defer(lambda: self._set_group_visible(_k, val))

                goal_op_slider = self.server.gui.add_slider(
                    "Goal Opacity",
                    min=0.05,
                    max=1.0,
                    step=0.05,
                    initial_value=self.view.opacity["goal"],
                )

                @goal_op_slider.on_update
                def _(event) -> None:
                    val = float(event.target.value)
                    self._defer(lambda: self._set_goal_opacity(val))

            with self.server.gui.add_folder("Joints / Targets", expand_by_default=False):
                self._joints_html = self.server.gui.add_html("")

        # ── Tab 5: Checkpoints ────────────────────────────────────────────
        with tabs.add_tab("Checkpoints", icon=viser.Icon.DATABASE):
            self.server.gui.add_html(
                '<div style="font-size:0.85em;line-height:1.25;padding:0 1em 0.5em 1em;">'
                f"<strong>Dir:</strong> {html.escape(str(self.playback.checkpoint.parent))}"
                "</div>"
            )
            self._ckpt_dropdown = self.server.gui.add_dropdown(
                "Checkpoint",
                options=[self.playback.checkpoint.name],
                initial_value=self.playback.checkpoint.name,
            )
            self._ckpt_user_event = Event()
            self._ckpt_user_event.set()

            @self._ckpt_dropdown.on_update
            def _(_) -> None:
                if self._ckpt_user_event.is_set():
                    self._defer(lambda: self._handle_checkpoint("selected"))

            ckpt_buttons = self.server.gui.add_button_group("", options=["Sync", "Use Latest"])

            @ckpt_buttons.on_click
            def _(event) -> None:
                mode = "refresh" if event.target.value == "Sync" else "latest"
                self._defer(lambda: self._handle_checkpoint(mode))

            self._defer(lambda: self._handle_checkpoint("refresh"))

    # ── Deferred GUI Action Handlers (run on main thread) ─────────────────

    def _toggle_pause(self) -> None:
        if self._is_paused:
            self.resume()
        else:
            self.pause()
        self._sync_ui_state()

    def _single_step(self) -> None:
        if self._is_paused:
            self._execute_step()
            self._needs_scene_update = True
            self._sync_ui_state()

    def _reset_env(self, selected: Optional[int], goal_only: bool) -> None:
        with self._sim_lock:
            self.playback.reset(selected=selected, goal_only=goal_only)
        if not goal_only:
            self._reward_bar.clear()
            self._reward_bar.refresh()
            self._reward_plotter.clear(self.view.selected)
            self._metric_plotter.clear(self.view.selected)
        self._sim_budget = 0.0
        self._last_error = None
        self._last_tick_time = time.perf_counter()
        self._needs_scene_update = True
        self._sync_ui_state()

    def _increase_speed(self) -> None:
        if self._speed_index < len(self.SPEED_MULTIPLIERS) - 1:
            self._speed_index += 1
            self._time_multiplier = self.SPEED_MULTIPLIERS[self._speed_index]
        self._sync_ui_state()

    def _decrease_speed(self) -> None:
        if self._speed_index > 0:
            self._speed_index -= 1
            self._time_multiplier = self.SPEED_MULTIPLIERS[self._speed_index]
        self._sync_ui_state()

    def _reset_speed(self) -> None:
        self._speed_index = self.SPEED_MULTIPLIERS.index(1.0)
        self._time_multiplier = 1.0
        self._sync_ui_state()

    def _set_actor(self, name: str) -> None:
        if name in self.playback.policy.actors and name != self.playback.actor:
            self.playback.select_actor(name)

    def _set_show_wm(self, val: bool) -> None:
        self.view.show_wm = val
        self._needs_scene_update = True

    def _set_wm_horizon(self, val: int) -> None:
        self.playback.horizon = max(1, val)
        if self.playback.tracker is not None:
            self.playback.tracker.horizon = self.playback.horizon

    def _set_wm_opacity(self, val: float) -> None:
        self.view.opacity["wm_hand"] = val
        self.view.opacity["wm_object"] = val
        self._needs_scene_update = True

    def _reseed_wm(self) -> None:
        if self.playback.tracker is not None:
            with self._sim_lock:
                self.playback.tracker.reseed()
            self._needs_scene_update = True

    def _select_env(self, idx: int) -> None:
        self.view.selected = max(0, min(self.env.num_envs - 1, idx))
        if self.view.selected != self._prev_selected:
            self._prev_selected = self.view.selected
            self._reward_bar.clear()
            self._reward_bar.refresh()
            self._reward_plotter.clear(self.view.selected)
            self._metric_plotter.clear(self.view.selected)
        self._needs_scene_update = True
        self._sync_ui_state()

    def _set_hide_others(self, val: bool) -> None:
        self.view.hide_others = val
        self._needs_scene_update = True

    def _set_track(self, val: bool) -> None:
        self.view.track = val
        self._needs_scene_update = True

    def _set_fov(self, val: float) -> None:
        self.view.fov = val
        self._needs_scene_update = True

    def _set_camera(self, name: str) -> None:
        self.view.camera = name
        self.view.camera_revision += 1
        self._needs_scene_update = True

    def _reset_camera(self) -> None:
        self.view.camera_revision += 1
        self._needs_scene_update = True

    def _set_group_visible(self, key: str, val: bool) -> None:
        self.view.groups[key] = val
        self._needs_scene_update = True

    def _set_debug_visible(self, key: str, val: bool) -> None:
        self.view.debug[key] = val
        self._needs_scene_update = True

    def _set_goal_opacity(self, val: float) -> None:
        self.view.opacity["goal"] = val
        self._needs_scene_update = True

    def _sync_available_metrics(self) -> None:
        avail = list(TASK_METRICS)
        if self.playback.tracker is not None:
            avail.extend(WM_METRICS)
        if self.playback.policy.failure is not None:
            avail.append("failure_prob")
        self._metric_plotter.set_available(avail)

    def _handle_checkpoint(self, mode: str) -> None:
        if mode in ("refresh", "latest"):
            entries = _scan_checkpoints(self.playback.checkpoint)
            labels = [f"{n}  ({t})" if t else n for n, t in entries]
            self._ckpt_user_event.clear()
            self._ckpt_dropdown.options = labels
            cur = next(
                (lbl for lbl in labels if lbl.startswith(self.playback.checkpoint.name)),
                self.playback.checkpoint.name,
            )
            self._ckpt_dropdown.value = cur
            self._ckpt_user_event.set()
            if mode == "refresh" or not entries:
                return
            name = entries[-1][0]
        else:
            name = str(self._ckpt_dropdown.value).split("  (")[0]

        target = self.playback.checkpoint.parent / name
        if target.is_file() and target != self.playback.checkpoint:
            print(f"[INFO] Hot-loading checkpoint {target}...", flush=True)
            preferred = self.playback.actor
            with self._sim_lock:
                self.playback.load(target, preferred)
                self.playback.reset(selected=None, goal_only=False)
            actors = list(self.playback.policy.actors.keys())
            self._actor_dropdown.options = actors
            self._actor_dropdown.value = self.playback.actor
            self._actor_dropdown.disabled = len(actors) < 2
            has_wm = self.playback.tracker is not None
            for ctrl in self._wm_controls:
                ctrl.disabled = not has_wm
            self.view.show_wm = has_wm
            self._sync_available_metrics()
            self._reward_bar.clear()
            self._reward_bar.refresh()
            self._reward_plotter.clear(self.view.selected)
            self._metric_plotter.clear(self.view.selected)
            self._ckpt_user_event.clear()
            cur = next(
                (lbl for lbl in self._ckpt_dropdown.options if lbl.startswith(name)),
                name,
            )
            self._ckpt_dropdown.value = cur
            self._ckpt_user_event.set()
            self._needs_scene_update = True
            self._sync_ui_state()
            print(f"[INFO] Loaded {name}", flush=True)

    # ── Playback Core ─────────────────────────────────────────────────────

    def pause(self) -> None:
        self._is_paused = True

    def resume(self) -> None:
        self._is_paused = False
        self._last_error = None
        self._sim_budget = 0.0
        self._last_tick_time = time.perf_counter()

    def _sync_ui_state(self) -> None:
        self._pause_button.label = "Play" if self._is_paused else "Pause"
        self._pause_button.icon = (
            viser.Icon.PLAYER_PLAY if self._is_paused else viser.Icon.PLAYER_PAUSE
        )
        self._update_status_display()
        self._update_joints_html()

    def _execute_step(self) -> bool:
        try:
            rewards, metrics = self.playback.step(self.view.selected)
            now = time.perf_counter()
            self._reward_bar.append(now, rewards)
            self._reward_bar.refresh()
            self._reward_plotter.append(rewards)
            self._reward_plotter.refresh()
            self._metric_plotter.append(metrics)
            self._metric_plotter.refresh()
            self._stats_steps += 1
            return True
        except Exception:
            self._last_error = traceback.format_exc()
            print(f"[ERROR] Exception during step:\n{self._last_error}", flush=True)
            self.pause()
            self._sync_ui_state()
            return False

    def _step_physics(self, dt: float) -> None:
        self._sim_budget += dt * self._time_multiplier
        self._was_capped = False
        if self._sim_budget < self.step_dt:
            return
        hit_deadline = False
        deadline = time.perf_counter() + self.frame_time
        while self._sim_budget >= self.step_dt:
            if not self._execute_step():
                self._sim_budget = 0.0
                return
            self._sim_budget -= self.step_dt
            if time.perf_counter() > deadline:
                hit_deadline = True
                break
        if hit_deadline:
            self._was_capped = self._sim_budget >= self.step_dt
            self._sim_budget = min(self._sim_budget, self.step_dt)

    def _process_actions(self) -> None:
        while self._actions:
            fn = self._actions.popleft()
            fn()

    def _sync_env_to_viewer(self) -> None:
        self._counter += 1
        if self._counter % 10 == 0:
            self._update_status_display()
            self._update_joints_html()

        should_submit = (self._counter % 2 == 0) and (
            not self._is_paused or self._needs_scene_update
        )
        if not should_submit:
            return

        with self._sim_lock:
            frame: SceneFrame = self.playback.frame()
        view_snapshot = SceneOptions(
            selected=self.view.selected,
            hide_others=self.view.hide_others,
            track=self.view.track,
            fov=self.view.fov,
            camera=self.view.camera,
            camera_revision=self.view.camera_revision,
            show_wm=self.view.show_wm,
            groups=dict(self.view.groups),
            opacity=dict(self.view.opacity),
            debug=dict(self.view.debug),
        )

        def _push() -> None:
            with self._sim_lock:
                with self.server.atomic():
                    self.scene.update(frame, view_snapshot)
                    self.server.flush()

        self._threadpool.submit(_push)
        self._needs_scene_update = False

    def _update_status_display(self) -> None:
        status = self.get_status()
        idx = self.view.selected
        rt_display = f"{status.actual_realtime:.2f}x" if status.actual_realtime > 0 else "—"
        capped = ' <span style="color:#e74c3c;">[CAPPED]</span>' if status.capped else ""
        error_line = ""
        if status.last_error:
            last_line = html.escape(status.last_error.strip().splitlines()[-1])
            error_line = (
                f'<br/><span style="color:#e74c3c;"><strong>Error:</strong> {last_line}</span>'
            )
        successes = int(self.env.successes[idx].item())
        lifted = bool(self.env.lifted_object[idx].item())
        tol = float(self.env.success_tolerance)
        self._status_html.content = (
            '<div style="font-size:0.85em;line-height:1.25;padding:0 1em 0.5em 1em;">'
            f'<strong>Status:</strong> {"Paused" if status.paused else "Running"}{capped}<br/>'
            f"<strong>Steps:</strong> {status.step_count}<br/>"
            f"<strong>Speed:</strong> {status.speed_label}<br/>"
            f"<strong>Target RT:</strong> {status.target_realtime:.2f}x<br/>"
            f"<strong>Actual RT:</strong> {rt_display} ({status.smoothed_fps:.0f} FPS)<br/>"
            f"<strong>Env #{idx}:</strong> successes={successes}, lifted={lifted}, tol={tol:.4f}"
            f"{error_line}</div>"
        )

    def _update_joints_html(self) -> None:
        idx = self.view.selected
        q = self.env.arm_hand_dof_pos[idx].detach().cpu().numpy()
        t = self.env.cur_targets[idx].detach().cpu().numpy()
        rows = [
            f"<tr><td style='padding:1px 6px;'>{i:02d} {html.escape(name)}</td>"
            f"<td style='padding:1px 6px;text-align:right;'>{q[i]:+.3f}</td>"
            f"<td style='padding:1px 6px;text-align:right;'>{t[i]:+.3f}</td></tr>"
            for i, name in enumerate(self.playback.joints)
        ]
        self._joints_html.content = (
            '<div style="max-height:240px;overflow-y:auto;font-family:monospace;font-size:0.75em;">'
            '<table style="width:100%;border-collapse:collapse;">'
            "<tr><th style='text-align:left;padding:2px 6px;'>Joint</th>"
            "<th style='text-align:right;padding:2px 6px;'>Pos</th>"
            "<th style='text-align:right;padding:2px 6px;'>Target</th></tr>"
            + "".join(rows)
            + "</table></div>"
        )

    def tick(self) -> bool:
        now = time.perf_counter()
        dt = now - self._last_tick_time
        self._last_tick_time = now

        self._process_actions()
        if not self._is_paused:
            self._step_physics(dt)

        self._time_until_next_render -= dt
        if self._time_until_next_render > 0:
            return False
        self._time_until_next_render += self.frame_time
        if self._time_until_next_render < -self.frame_time:
            self._time_until_next_render = 0.0

        self._sync_env_to_viewer()
        self._stats_frames += 1
        return True

    def _update_stats(self) -> None:
        if self._is_paused:
            return
        now = time.perf_counter()
        dt = now - self._stats_last_time
        if dt >= 0.5:
            self._fps = self._stats_frames / dt
            self._sps = self._stats_steps / dt
            self._stats_frames = 0
            self._stats_steps = 0
            self._stats_last_time = now

    @staticmethod
    def _format_speed(multiplier: float) -> str:
        if multiplier == 1.0:
            return "1x"
        inv = 1.0 / multiplier
        inv_rounded = round(inv)
        if abs(inv - inv_rounded) < 1e-9 and inv_rounded > 0:
            return f"1/{inv_rounded}x"
        return f"{multiplier:.3g}x"

    def get_status(self) -> ViewerStatus:
        return ViewerStatus(
            paused=self._is_paused,
            step_count=self.playback.steps,
            speed_multiplier=self._time_multiplier,
            speed_label=self._format_speed(self._time_multiplier),
            target_realtime=self._time_multiplier,
            actual_realtime=self._sps * self.step_dt,
            smoothed_fps=self._fps,
            capped=self._was_capped,
            last_error=self._last_error,
        )

    def run(self, max_steps: Optional[int] = None, catch_signals: bool = True) -> None:
        self._interrupted = False
        now = time.perf_counter()
        self._stats_last_time = now
        self._last_tick_time = now
        self._sync_ui_state()

        prev_sigint = None
        prev_sigterm = None
        try:
            if catch_signals:
                try:
                    prev_sigint = signal.signal(signal.SIGINT, self._signal_handler)
                    prev_sigterm = signal.signal(signal.SIGTERM, self._signal_handler)
                except ValueError:
                    pass

            while not self._interrupted and (
                max_steps is None or self.playback.steps < max_steps
            ):
                if not self.tick():
                    time.sleep(0.001)
                self._update_stats()
        finally:
            self.close()
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

    def _signal_handler(self, signum: int, frame: Any) -> None:
        del signum, frame
        self._interrupted = True
        print("\nShutting down Viser viewer...", flush=True)

    def close(self) -> None:
        self._threadpool.shutdown(wait=True)
        self.server.stop()
