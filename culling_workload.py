"""
カリング前後の処理量と、最終2D出力の一致を測るサンプル。

比較する経路:
1. no culling          : 全三角形をクリッピングへ送る
2. object culling      : 物体の境界球で視錐台外を除く
3. object+triangle     : 物体と三角形の両方で除く
4. margin 9 deg        : レイテンシ対策に判定視錐台を広げる

影・反射・透明物体のように画角外から寄与する要素は含まない。
その条件では、カリングで除いた三角形は最終画素へ寄与しないため、
全経路のフレームバッファが完全一致するはずである。
"""

import hashlib
import time
from dataclasses import dataclass

import numpy as np


WIDTH = 256
HEIGHT = 144
HFOV_DEG = 90.0
VFOV_DEG = 60.0
NEAR = 0.5
FAR = 55.0
BACKGROUND = np.array([0.02, 0.03, 0.05])


@dataclass
class Stats:
    sphere_tests: int = 0
    triangles_submitted: int = 0
    clip_vertex_tests: int = 0
    projected_vertices: int = 0
    raster_triangles: int = 0
    fragment_candidates: int = 0
    depth_pass_fragments: int = 0


@dataclass
class Scene:
    vertices: np.ndarray          # shape: (triangle_count, 3, 3)
    colors: np.ndarray            # shape: (triangle_count, 3)
    object_ranges: list           # [(start, end), ...]
    object_centers: np.ndarray    # shape: (object_count, 3)
    object_radii: np.ndarray      # shape: (object_count,)
    triangle_centers: np.ndarray  # shape: (triangle_count, 3)
    triangle_radii: np.ndarray    # shape: (triangle_count,)


def normalize(vector):
    return vector / np.linalg.norm(vector)


def make_scene(object_count=500, triangles_per_object=24, seed=20261225):
    """カメラ周囲360度に物体を置いた決定的なテストシーンを作る。"""
    rng = np.random.default_rng(seed)
    light_direction = normalize(np.array([0.4, 0.8, 0.3]))

    all_vertices = []
    all_colors = []
    object_ranges = []
    object_centers = []
    object_radii = []

    for _ in range(object_count):
        direction = normalize(rng.normal(size=3))
        center = direction * rng.uniform(7.0, 46.0)
        object_radius = rng.uniform(0.7, 1.8)
        base_color = rng.uniform(0.25, 0.95, size=3)

        start = len(all_vertices)
        object_vertices = []

        for _ in range(triangles_per_object):
            triangle_center = center + normalize(rng.normal(size=3)) * rng.uniform(
                0.0, object_radius
            )

            normal = normalize(rng.normal(size=3))
            helper = np.array([0.0, 1.0, 0.0])
            if abs(np.dot(normal, helper)) > 0.9:
                helper = np.array([1.0, 0.0, 0.0])
            tangent = normalize(np.cross(normal, helper))
            bitangent = np.cross(normal, tangent)

            size = rng.uniform(0.22, 0.55)
            rotation = rng.uniform(0.0, 2.0 * np.pi)
            vertices = []
            for k in range(3):
                angle = rotation + k * 2.0 * np.pi / 3.0
                offset = size * (np.cos(angle) * tangent + np.sin(angle) * bitangent)
                vertices.append(triangle_center + offset)

            vertices = np.array(vertices)
            object_vertices.append(vertices)
            all_vertices.append(vertices)

            shade = 0.35 + 0.65 * abs(np.dot(normal, light_direction))
            all_colors.append(np.clip(base_color * shade, 0.0, 1.0))

        object_vertices = np.concatenate(object_vertices, axis=0)
        actual_center = object_vertices.mean(axis=0)
        actual_radius = np.max(np.linalg.norm(object_vertices - actual_center, axis=1))

        object_ranges.append((start, len(all_vertices)))
        object_centers.append(actual_center)
        object_radii.append(actual_radius + 1e-9)

    vertices = np.array(all_vertices)
    triangle_centers = vertices.mean(axis=1)
    triangle_radii = np.max(
        np.linalg.norm(vertices - triangle_centers[:, None, :], axis=2), axis=1
    ) + 1e-9

    return Scene(
        vertices=vertices,
        colors=np.array(all_colors),
        object_ranges=object_ranges,
        object_centers=np.array(object_centers),
        object_radii=np.array(object_radii),
        triangle_centers=triangle_centers,
        triangle_radii=triangle_radii,
    )


def frustum_planes(margin_deg=0.0):
    """
    視錐台の6平面を返す。各平面は n・p + d >= 0 が内側。
    margin_deg は判定用視錐台だけを広げる。実際の描画範囲は広げない。
    """
    tan_h = np.tan(np.deg2rad((HFOV_DEG + 2.0 * margin_deg) / 2.0))
    tan_v = np.tan(np.deg2rad((VFOV_DEG + 2.0 * margin_deg) / 2.0))

    raw_planes = [
        (np.array([0.0, 0.0, 1.0]), -NEAR),   # near
        (np.array([0.0, 0.0, -1.0]), FAR),    # far
        (np.array([1.0, 0.0, tan_h]), 0.0),   # left
        (np.array([-1.0, 0.0, tan_h]), 0.0),  # right
        (np.array([0.0, 1.0, tan_v]), 0.0),   # bottom
        (np.array([0.0, -1.0, tan_v]), 0.0),  # top
    ]

    planes = []
    for normal, d in raw_planes:
        length = np.linalg.norm(normal)
        planes.append((normal / length, d / length))
    return planes


def sphere_intersects_frustum(center, radius, planes):
    """境界球が視錐台と交わる可能性があるか。保守的判定。"""
    return all(np.dot(normal, center) + d >= -radius for normal, d in planes)


def clip_polygon(polygon, planes, stats):
    """Sutherland-Hodgman法で多角形を実際の視錐台へクリップする。"""
    for normal, d in planes:
        if not polygon:
            break

        stats.clip_vertex_tests += len(polygon)
        clipped = []
        previous = polygon[-1]
        previous_distance = np.dot(normal, previous) + d

        for current in polygon:
            current_distance = np.dot(normal, current) + d
            current_inside = current_distance >= 0.0
            previous_inside = previous_distance >= 0.0

            if current_inside != previous_inside:
                t = previous_distance / (previous_distance - current_distance)
                clipped.append(previous + t * (current - previous))
            if current_inside:
                clipped.append(current)

            previous = current
            previous_distance = current_distance

        polygon = clipped

    return polygon


def rasterize_polygon(polygon, color, framebuffer, depth_buffer, stats):
    """クリップ済み多角形を扇形分割し、深度判定しながら描く。"""
    if len(polygon) < 3:
        return

    focal_x = (WIDTH / 2.0) / np.tan(np.deg2rad(HFOV_DEG / 2.0))
    focal_y = (HEIGHT / 2.0) / np.tan(np.deg2rad(VFOV_DEG / 2.0))

    projected = []
    for point in polygon:
        x = WIDTH / 2.0 + focal_x * point[0] / point[2]
        y = HEIGHT / 2.0 - focal_y * point[1] / point[2]
        projected.append((x, y, point[2]))
    stats.projected_vertices += len(projected)

    for i in range(1, len(projected) - 1):
        triangle = (projected[0], projected[i], projected[i + 1])
        stats.raster_triangles += 1

        min_x = max(0, int(np.floor(min(p[0] for p in triangle))))
        max_x = min(WIDTH - 1, int(np.ceil(max(p[0] for p in triangle))))
        min_y = max(0, int(np.floor(min(p[1] for p in triangle))))
        max_y = min(HEIGHT - 1, int(np.ceil(max(p[1] for p in triangle))))
        if min_x > max_x or min_y > max_y:
            continue

        stats.fragment_candidates += (max_x - min_x + 1) * (max_y - min_y + 1)

        (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = triangle
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-12:
            continue

        for pixel_y in range(min_y, max_y + 1):
            center_y = pixel_y + 0.5
            for pixel_x in range(min_x, max_x + 1):
                center_x = pixel_x + 0.5

                w0 = ((y1 - y2) * (center_x - x2)
                      + (x2 - x1) * (center_y - y2)) / denominator
                w1 = ((y2 - y0) * (center_x - x2)
                      + (x0 - x2) * (center_y - y2)) / denominator
                w2 = 1.0 - w0 - w1

                if w0 < 0.0 or w1 < 0.0 or w2 < 0.0:
                    continue

                inverse_z = w0 / z0 + w1 / z1 + w2 / z2
                depth = 1.0 / inverse_z

                if depth < depth_buffer[pixel_y, pixel_x]:
                    depth_buffer[pixel_y, pixel_x] = depth
                    framebuffer[pixel_y, pixel_x] = color
                    stats.depth_pass_fragments += 1


def render(scene, object_culling=False, triangle_culling=False, margin_deg=0.0):
    framebuffer = np.tile(BACKGROUND, (HEIGHT, WIDTH, 1)).astype(np.float64)
    depth_buffer = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float64)
    stats = Stats()

    clip_planes = frustum_planes(margin_deg=0.0)
    culling_planes = frustum_planes(margin_deg=margin_deg)

    for object_index, (start, end) in enumerate(scene.object_ranges):
        if object_culling:
            stats.sphere_tests += 1
            if not sphere_intersects_frustum(
                scene.object_centers[object_index],
                scene.object_radii[object_index],
                culling_planes,
            ):
                continue

        for triangle_index in range(start, end):
            if triangle_culling:
                stats.sphere_tests += 1
                if not sphere_intersects_frustum(
                    scene.triangle_centers[triangle_index],
                    scene.triangle_radii[triangle_index],
                    culling_planes,
                ):
                    continue

            stats.triangles_submitted += 1
            polygon = [vertex.copy() for vertex in scene.vertices[triangle_index]]
            polygon = clip_polygon(polygon, clip_planes, stats)
            rasterize_polygon(
                polygon,
                scene.colors[triangle_index],
                framebuffer,
                depth_buffer,
                stats,
            )

    return framebuffer, stats


def framebuffer_hash(framebuffer):
    return hashlib.sha256(framebuffer.tobytes()).hexdigest()[:12]


def ascii_preview(framebuffer):
    luminance = framebuffer @ np.array([0.2126, 0.7152, 0.0722])
    small = luminance[::8, ::4]
    chars = " .:-=+*#%@"
    print("\n[final 2D output]")
    for row in small:
        print("".join(
            chars[min(int(np.clip(v, 0.0, 1.0) * len(chars)), len(chars) - 1)]
            for v in row
        ))


def main():
    scene = make_scene()
    configs = [
        ("no culling", {}),
        ("object culling", {"object_culling": True}),
        ("object+triangle", {"object_culling": True, "triangle_culling": True}),
        ("margin 9 deg", {
            "object_culling": True,
            "triangle_culling": True,
            "margin_deg": 9.0,
        }),
    ]

    results = []
    reference_frame = None

    for name, kwargs in configs:
        framebuffer, stats = render(scene, **kwargs)

        if reference_frame is None:
            reference_frame = framebuffer
        exact_match = np.array_equal(framebuffer, reference_frame)

        times = []
        for _ in range(3):
            start = time.perf_counter()
            render(scene, **kwargs)
            times.append((time.perf_counter() - start) * 1000.0)

        results.append((name, stats, exact_match, framebuffer_hash(framebuffer),
                        float(np.median(times))))

    baseline = results[0][1]
    print(f"scene: {len(scene.object_ranges)} objects, "
          f"{len(scene.vertices)} triangles, output {WIDTH}x{HEIGHT}")
    print(f"FOV: {HFOV_DEG:.0f} x {VFOV_DEG:.0f} deg, near={NEAR}, far={FAR}")
    print()
    print(f"{'path':18s} {'sphere':>8s} {'triangles':>10s} {'clip tests':>11s} "
          f"{'frag cand.':>11s} {'depth pass':>11s} {'time ms':>9s}  match/hash")

    for name, stats, exact_match, digest, median_ms in results:
        print(f"{name:18s} {stats.sphere_tests:8d} {stats.triangles_submitted:10d} "
              f"{stats.clip_vertex_tests:11d} {stats.fragment_candidates:11d} "
              f"{stats.depth_pass_fragments:11d} {median_ms:9.2f}  "
              f"{exact_match}/{digest}")

    print()
    for name, stats, _, _, median_ms in results[1:]:
        triangle_reduction = 100.0 * (
            1.0 - stats.triangles_submitted / baseline.triangles_submitted
        )
        clip_reduction = 100.0 * (
            1.0 - stats.clip_vertex_tests / baseline.clip_vertex_tests
        )
        print(f"{name:18s} submitted triangles -{triangle_reduction:.1f}%, "
              f"clip vertex tests -{clip_reduction:.1f}%")

    assert all(exact_match for _, _, exact_match, _, _ in results)
    ascii_preview(reference_frame)


if __name__ == "__main__":
    main()
