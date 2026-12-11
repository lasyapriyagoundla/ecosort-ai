import { Switch } from "./ui/form";

export function OverlayToggles({ boxes, tint, onBoxes, onTint }: { boxes: boolean; tint: boolean; onBoxes: (v: boolean) => void; onTint: (v: boolean) => void }) {
  return (
    <div className="flex flex-wrap gap-x-6" role="group" aria-label="Overlay options">
      <Switch id="ov-boxes" label="Boxes" checked={boxes} onCheckedChange={onBoxes} />
      <Switch id="ov-tint" label="Organic tint" checked={tint} onCheckedChange={onTint} />
    </div>
  );
}
