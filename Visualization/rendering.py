"""Dual-view frames and incremental GIF writing, without retaining whole movies."""
from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def visual_config(simulator):
    simulator.update(use_render=False, image_observation=True,
        state_observation_with_offscreen_render=True, window_size=[640, 480],
        show_interface=False, show_logo=False, show_fps=False,
        sensors={"main_camera": []}, interface_panel=[], force_destroy=True)


class StreamingGIF:
    def __init__(self, path):
        self.stream = Path(path).open("wb")
        self.previous = self.previous_time = None
        self.frames = 0

    def write(self, frame, duration):
        # Pillow's own frame encoder, with a local palette per frame. ImageIO's
        # legacy GIF header assumptions are incompatible with installed Pillow.
        from PIL import GifImagePlugin
        indexed = Image.fromarray(frame).quantize(colors=256, method=Image.Quantize.FASTOCTREE)
        if self.frames == 0:
            for block in GifImagePlugin._get_global_header(indexed, {"loop": 0}):
                self.stream.write(block)
        GifImagePlugin._write_frame_data(self.stream, indexed, (0, 0),
            {"duration": round(duration * 1000), "disposal": 2, "include_color_table": self.frames > 0})
        self.frames += 1

    def append(self, image, timestamp):
        if self.previous is not None:
            self.write(self.previous, max(.02, timestamp - self.previous_time))
        self.previous, self.previous_time = np.asarray(image), float(timestamp)

    def close(self):
        if self.previous is not None:
            self.write(self.previous, 1.5)
        self.stream.write(b";")
        self.stream.close()


class DualView:
    def __init__(self, method, *, wm_weight=None, terminal_q=False):
        self.method, self.wm_weight, self.terminal_q = method, wm_weight, terminal_q
        self.nodes = []
        self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
        self.large = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 23)

    def clear(self):
        for node in self.nodes:
            if not node.is_empty():
                node.remove_node()
        self.nodes.clear()

    def paths(self, result):
        if result is None:
            return []
        paths = [(result.coarse_path.xy, (245, 190, 40), 6)]
        if result.stage.use_residual:
            paths.append((result.refined_path.xy, (230, 45, 35), 4))
        if result.stage.use_mppi:
            xy = result.debug.get("final_mppi_xy")
            if xy is not None:
                paths.append((xy, (30, 210, 235), 3))
        return paths

    def frame(self, env, result, *, scene, episode, step, reward, cost,
              crash, offroad, info, done, action):
        import pygame
        from panda3d.core import LineSegs, NodePath, Vec3
        from lattice.frenet_metadrive import _world_to_topdown_screen
        native = env.unwrapped_metadrive
        self.clear()
        paths = self.paths(result)
        for points, color, width in paths:
            points = np.asarray(points, dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
                continue
            lines = LineSegs("visualization_only_path")
            lines.setThickness(width)
            lines.setColor(*(v / 255 for v in color), 1.)
            lines.moveTo(float(points[0, 0]), float(points[0, 1]), .23)
            for point in points[1:]:
                lines.drawTo(float(point[0]), float(point[1]), .23)
            node = NodePath(lines.create())
            node.reparentTo(native.engine.render)
            node.setLightOff();node.setShaderOff();node.setDepthTest(False);node.setDepthWrite(False)
            self.nodes.append(node)
        # Explicit world-coordinate camera pose avoids the installed chase
        # camera's historical -Y queue convention. This moves no physics object.
        vehicle = native.agent
        x, y = map(float, vehicle.position[:2])
        yaw = float(vehicle.heading_theta)
        fx, fy = math.cos(yaw), math.sin(yaw)
        native.engine.main_camera.run_task = False
        native.engine.camera.setPos(x - 8 * fx, y - 8 * fy, 4.2)
        native.engine.camera.lookAt(Vec3(x + 8 * fx, y + 8 * fy, .7))
        native.engine.graphicsEngine.renderFrame()
        native.engine.graphicsEngine.renderFrame()
        texture = native.engine.win.getDisplayRegion(1).getScreenshot()
        front = np.frombuffer(texture.getRamImageAs("RGB"), dtype=np.uint8).reshape(
            texture.getYSize(), texture.getXSize(), 3)[::-1].copy()
        if front.shape != (480, 640, 3) or front.std() < 1:
            raise RuntimeError("Invalid/blank main-camera frame")
        native.render(mode="topdown", window=False, screen_size=(640, 480),
            film_size=(1600, 1600), scaling=8, num_stack=15, history_smooth=1,
            target_agent_heading_up=True, draw_target_vehicle_trajectory=True)
        renderer = native.top_down_renderer
        for points, color, width in paths:
            points = np.asarray(points, dtype=float)
            if points.ndim != 2 or points.shape[1] != 2:
                continue
            pixels = [_world_to_topdown_screen(renderer, p) for p in points]
            for a, b in zip(pixels[:-1], pixels[1:]):
                pygame.draw.line(renderer.screen_canvas, color, a, b, width)
        bev = pygame.surfarray.array3d(renderer.screen_canvas).transpose(1, 0, 2).copy()
        image = Image.new("RGB", (1280, 704), (18, 24, 34))
        image.paste(Image.fromarray(front), (0, 88))
        image.paste(Image.fromarray(bev), (640, 88))
        draw = ImageDraw.Draw(image)
        status = ("TECHNICAL PREVIEW" if info.get("end_reason") == "technical_preview_cutoff" else
                  "SUCCESS (collision-free)" if info.get("success", 0) and not crash
                  else "FAILURE" if done else "RUNNING")
        status_color = (70, 225, 140) if status.startswith("SUCCESS") else ((255, 110, 105) if done else (225, 225, 225))
        draw.text((16, 8), f"{self.method}  |  {episode:03d}/100  |  scene {scene}", font=self.large, fill="white")
        draw.text((16, 40), f"Step {step:04d}   t={step * .1:.1f}s   speed={float(vehicle.speed):.2f} m/s   "
                  f"route={float(info.get('route_completion', 0)):.1%}", font=self.font, fill=(220, 225, 230))
        draw.text((16, 65), "MAIN CAMERA", font=self.font, fill=(140, 200, 255))
        draw.text((656, 65), "BEV / EGO HEADING UP", font=self.font, fill=(140, 200, 255))
        draw.text((16, 580), status, font=self.large, fill=status_color)
        draw.text((16, 615), f"Return {reward:.2f}   Safety cost {cost:.3f}   "
                  f"Steer {float(action[0]):+.3f}   Pedal {float(action[1]):+.3f}", font=self.font, fill="white")
        draw.text((16, 642), f"Collision ever: {'YES' if crash else 'NO'}    Offroad ever: {'YES' if offroad else 'NO'}    "
                  f"End: {info.get('end_reason', '-') if done else '-'}", font=self.font, fill=(255, 190, 135))
        legend = "Yellow: Lattice"
        if result is not None and result.stage.use_residual:
            legend += "   Red: SAC"
        if result is not None and result.stage.use_mppi:
            legend += "   Cyan: MPPI rollout"
        if result is None:
            legend = "Original TD-MPC2 recorded controls; exact-transition replay"
        if self.wm_weight is not None:
            legend += f"   WM lambda={self.wm_weight:g}" + (" + terminal Q" if self.terminal_q else " (reward only)")
        draw.text((16, 676), legend, font=self.font, fill=(200, 215, 225))
        return image
