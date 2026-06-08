interface Props {
  confidence: "high" | "medium" | "low";
  faithfulness: number;
  flags: string[];
}

const CONFIG = {
  high:   { label: "High confidence",   cls: "conf-high",   icon: "●" },
  medium: { label: "Medium confidence", cls: "conf-medium", icon: "◑" },
  low:    { label: "Low confidence",    cls: "conf-low",    icon: "○" },
};

export function ConfidenceBadge({ confidence, faithfulness, flags }: Props) {
  const { label, cls, icon } = CONFIG[confidence];
  const pct = Math.round(faithfulness * 100);

  return (
    <div className={`confidence-badge ${cls}`} title={`Faithfulness: ${pct}%${flags.length ? " · " + flags.join(", ") : ""}`}>
      <span className="conf-icon">{icon}</span>
      <span className="conf-label">{label}</span>
      <span className="conf-pct">{pct}% grounded</span>
    </div>
  );
}
