// Dimensions are in millimeters. The bottom face rests on Z = 0.
length = 50;
width = 50;
height = 30;
chamfer = 1;

translate([-length / 2, -width / 2, 0])
hull() {
    translate([chamfer, chamfer, 0])
        cube([length - 2 * chamfer, width - 2 * chamfer, height]);
    translate([0, chamfer, chamfer])
        cube([length, width - 2 * chamfer, height - 2 * chamfer]);
    translate([chamfer, 0, chamfer])
        cube([length - 2 * chamfer, width, height - 2 * chamfer]);
}

// 本文件主要代码由 AI 助手完成。
