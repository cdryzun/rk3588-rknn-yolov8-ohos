import { common } from "@kit.AbilityKit";
import { util } from "@kit.ArkTS";

const PALETTE: string[] = [
  "#22C55E", "#38BDF8", "#F97316", "#EAB308", "#EC4899",
  "#A855F7", "#14B8A6", "#EF4444", "#84CC16", "#06B6D4",
  "#F59E0B", "#6366F1", "#10B981", "#F43F5E", "#8B5CF6",
  "#0EA5E9", "#FB7185", "#34D399", "#FBBF24", "#60A5FA"
];

const FALLBACK_COCO_80: string[] = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
  "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
  "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
  "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
  "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
  "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
  "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
  "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
  "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
  "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
  "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
  "hair drier", "toothbrush"
];

export class CocoLabels {
  private labels: string[];

  constructor(labels: string[]) {
    this.labels = labels.length > 0 ? labels : FALLBACK_COCO_80;
  }

  labelFor(classId: number): string {
    if (classId >= 0 && classId < this.labels.length) {
      return this.labels[classId];
    }
    return `cls_${classId}`;
  }

  colorFor(classId: number): string {
    const idx = ((classId % PALETTE.length) + PALETTE.length) % PALETTE.length;
    return PALETTE[idx];
  }

  static createDefault(): CocoLabels {
    return new CocoLabels(FALLBACK_COCO_80);
  }

  static async loadFromRawfile(context: common.UIAbilityContext): Promise<CocoLabels> {
    try {
      const bytes = await context.resourceManager.getRawFileContent("labels/coco_80_labels_list.txt");
      const decoder = util.TextDecoder.create("utf-8");
      const text = decoder.decodeToString(bytes);
      const parsed: string[] = [];
      const lines = text.split(/\r?\n/);
      for (let i = 0; i < lines.length; i++) {
        const trimmed = lines[i].trim();
        if (trimmed.length > 0) {
          parsed.push(trimmed);
        }
      }
      return parsed.length > 0 ? new CocoLabels(parsed) : CocoLabels.createDefault();
    } catch (_err) {
      return CocoLabels.createDefault();
    }
  }
}
