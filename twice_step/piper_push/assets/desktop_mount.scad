// PiPER 桌面安装板的仿真重建，尺寸单位 mm，底面 z=0。
// 依据同目录的 desktop_mount_drawing.pdf 及 AgileX PiPER 手册 §2.5。
// 从图中 260 mm 长边按比例读取的未标尺寸：外角 R10、中央孔 Ø40、
// 槽中心 y=±25。M5 螺纹用 Ø4.2 mm 圆孔近似。
$fn = 48;
length = 260;
width = 100;
thickness = 12;
corner_radius = 10;
center_hole_d = 40;
slot_length = 56;
slot_width = 6;
counterbore_depth = 5.7;

color([0.10, 0.10, 0.11])
difference() {
    linear_extrude(height = thickness)
        difference() {
            offset(r = corner_radius)
                square([length - 2*corner_radius, width - 2*corner_radius], center = true);
            circle(d = center_hole_d);
            for (x = [-35, 35], y = [-35, 35])
                translate([x, y]) circle(d = 4.2);
            for (x = [-115, -70, 70, 115], y = [-40, 40])
                translate([x, y]) circle(d = 5.5);
            for (x = [-70, 70], y = [-25, 25])
                hull()
                    for (sign = [-1, 1])
                        translate([x + sign*(slot_length-slot_width)/2, y])
                            circle(d = slot_width);
        }
    // 图中可见沉孔的一面朝上，直径 10 mm、深 5.7 mm。
    for (x = [-115, -70, 70, 115], y = [-40, 40])
        translate([x, y, thickness - counterbore_depth])
            cylinder(d = 10, h = counterbore_depth + 0.1);
}

// 本文件主要代码由 AI 助手完成。
