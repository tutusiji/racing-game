// Car catalog for the garage: Bruno Simon's folio car (real GLB model,
// MIT), six BYD best-sellers, the Fangchengbao Leopard 5 + Shark pickup and the
// Yangwang U9 supercar, rebuilt as flat-shaded low-poly procedural
// models. Only the U9 carries a rear wing. Performance numbers are game tuning (1-10) and genuinely feed the
// driving physics in engine.ts: top speed cap, acceleration, steering.

export type CarId =
  | "simon"
  | "fangchengbao"
  | "shark"
  | "seal"
  | "han"
  | "qinplus"
  | "songplus"
  | "yuanplus"
  | "seagull"
  | "yangwangu9";

export interface CarColor {
  name: string;
  hex: string;
}

export interface CarSpec {
  id: CarId;
  name: string;
  brand: string;
  tagline: string;
  /** Rim face pattern name; drawn procedurally in world.ts, one per car. */
  wheel: string;
  colors: CarColor[];
  /** 1-10 display + physics tuning. */
  perf: { top: number; accel: number; handling: number };
  /** Visual length in metres (game scale), used by the 2D fallback. */
  length: number;
  /** GLB URL for the Simon cars; null = procedural model. */
  glb: string | null;
}

export const CARS: CarSpec[] = [
  {
    id: "simon",
    wheel: "五芒星",
    name: "Simon 小车",
    brand: "Bruno Simon folio",
    tagline: "原版小车本车，转向贼灵，弯道小王子",
    colors: [
      { name: "活力橙", hex: "#ff7a3c" },
      { name: "天空蓝", hex: "#3ca9e8" },
      { name: "柠檬黄", hex: "#ffc93c" },
      { name: "薄荷绿", hex: "#4fd8a5" },
    ],
    perf: { top: 6, accel: 7, handling: 9 },
    length: 3.55,
    glb: "https://tuziki.com/race-assets/default.glb",
  },
  {
    id: "fangchengbao",
    wheel: "齿轮",
    name: "方程豹豹5",
    brand: "方程豹 · 硬派越野",
    tagline: "方盒子硬派越野，外挂备胎，烂路也能冲",
    colors: [
      { name: "瓦特纳蓝", hex: "#35566b" },
      { name: "雪域白", hex: "#eef2f4" },
      { name: "极夜黑", hex: "#23262b" },
      { name: "沙漠黄", hex: "#c8a15a" },
    ],
    perf: { top: 7, accel: 8, handling: 6 },
    length: 4.05,
    glb: null,
  },
  {
    id: "shark",
    wheel: "鲨齿",
    name: "方程豹鲨鱼",
    brand: "方程豹 · 新能源皮卡",
    tagline: "橙红方正皮卡，贯穿灯带加货斗，拉货也拉风",
    colors: [
      { name: "鲨鱼橙红", hex: "#f04a24" },
      { name: "雪域白", hex: "#eef2f4" },
      { name: "极夜黑", hex: "#23262b" },
      { name: "深海蓝", hex: "#1e4a6b" },
    ],
    perf: { top: 8, accel: 8, handling: 6 },
    length: 4.45,
    glb: null,
  },
  {
    id: "seal",
    wheel: "旋风涡纹",
    name: "比亚迪海豹",
    brand: "比亚迪 · 海洋网",
    tagline: "最矮最宽溜背轿跑，极速和加速都拉满",
    colors: [
      { name: "亚特兰蒂斯灰", hex: "#8a97a5" },
      { name: "极光白", hex: "#eef2f4" },
      { name: "活力蓝", hex: "#2c7be8" },
      { name: "熔岩红", hex: "#d63a2e" },
    ],
    perf: { top: 9, accel: 9, handling: 7 },
    length: 4.05,
    glb: null,
  },
  {
    id: "han",
    wheel: "太极",
    name: "比亚迪汉",
    brand: "比亚迪 · 王朝网",
    tagline: "最长三厢旗舰敞篷版，龙颜贯穿尾灯",
    colors: [
      { name: "时光灰", hex: "#6e7681" },
      { name: "雪域白", hex: "#f4f6f8" },
      { name: "赤帝红", hex: "#a8232a" },
      { name: "极光蓝", hex: "#35507a" },
    ],
    perf: { top: 8, accel: 7, handling: 6 },
    length: 4.3,
    glb: null,
  },
  {
    id: "qinplus",
    wheel: "轮回眼",
    name: "比亚迪秦PLUS",
    brand: "比亚迪 · 王朝网",
    tagline: "最短最窄紧凑敞篷版，大格栅好停车",
    colors: [
      { name: "雪域白", hex: "#f4f6f8" },
      { name: "时光灰", hex: "#7a828c" },
      { name: "曜石黑", hex: "#23262b" },
      { name: "冰川蓝", hex: "#7fb8d8" },
    ],
    perf: { top: 6, accel: 6, handling: 7 },
    length: 3.72,
    glb: null,
  },
  {
    id: "songplus",
    wheel: "蜂窝",
    name: "比亚迪宋PLUS",
    brand: "比亚迪 · 王朝网",
    tagline: "中型 SUV 高坐姿，视野好，过弯要收着点",
    colors: [
      { name: "苍烟色", hex: "#7d8b84" },
      { name: "雪域白", hex: "#f4f6f8" },
      { name: "时光灰", hex: "#6e7681" },
      { name: "远山青", hex: "#3e6b6b" },
    ],
    perf: { top: 7, accel: 6, handling: 6 },
    length: 3.92,
    glb: null,
  },
  {
    id: "yuanplus",
    wheel: "刀锋",
    name: "比亚迪元PLUS",
    brand: "比亚迪 · 王朝网",
    tagline: "紧凑 SUV，起步窜，城市穿梭一把好手",
    colors: [
      { name: "攀岩灰", hex: "#8b9096" },
      { name: "滑雪白", hex: "#f4f6f8" },
      { name: "冲浪蓝", hex: "#3c8fd8" },
      { name: "探索绿", hex: "#4a9e6b" },
    ],
    perf: { top: 7, accel: 8, handling: 7 },
    length: 3.65,
    glb: null,
  },
  {
    id: "seagull",
    wheel: "雪花",
    name: "比亚迪海鸥",
    brand: "比亚迪 · 海洋网",
    tagline: "小型两厢短小精悍，极速不高但钻缝无敌",
    colors: [
      { name: "萌芽绿", hex: "#9ede6a" },
      { name: "暖阳白", hex: "#f7f3e8" },
      { name: "极夜黑", hex: "#23262b" },
      { name: "桃桃粉", hex: "#f2a7bb" },
    ],
    perf: { top: 5, accel: 7, handling: 9 },
    length: 3.1,
    glb: null,
  },
  {
    id: "yangwangu9",
    wheel: "写轮眼",
    name: "仰望U9",
    brand: "仰望 · 纯电超跑",
    tagline: "四电机敞篷超跑，蝴蝶门加大尾翼，极速天花板",
    colors: [
      { name: "曜石红", hex: "#c8102e" },
      { name: "星云银", hex: "#c7ccd1" },
      { name: "极夜黑", hex: "#1b1e24" },
      { name: "竞速黄", hex: "#f5c518" },
    ],
    perf: { top: 10, accel: 10, handling: 8 },
    length: 4.2,
    glb: null,
  },
];

/** Resolve a stored / remote car id. The retired Simon old-school car
 *  maps to the Fangchengbao Leopard 5 that replaced it in the garage. */
export function resolveCarId(
  id: string | null | undefined,
  fallback: CarId = "simon",
): CarId {
  if (id === "simon-old") return "fangchengbao";
  return id && isCarId(id) ? id : fallback;
}

export function carById(id: string | null | undefined): CarSpec {
  return CARS.find((c) => c.id === resolveCarId(id)) ?? CARS[0]!;
}

export function isCarId(id: string): id is CarId {
  return CARS.some((c) => c.id === id);
}

/** Physics derived from the 1-10 performance numbers. */
export function carPhysics(spec: CarSpec): {
  topSpeed: number;
  boostSpeed: number;
  accel: number;
  boostAccel: number;
  steerRate: number;
  grip: number;
} {
  const topSpeed = 29 + spec.perf.top * 0.85;
  return {
    topSpeed,
    boostSpeed: topSpeed * 1.32,
    accel: 17 * (0.8 + spec.perf.accel * 0.045),
    boostAccel: 25 * (0.8 + spec.perf.accel * 0.045),
    steerRate: 2.05 * (0.84 + spec.perf.handling * 0.04),
    grip: 6.2 + spec.perf.handling * 0.22,
  };
}
