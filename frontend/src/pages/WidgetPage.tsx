import { useState } from "react";
import { ArrowLeft, ArrowRight, Calculator, RotateCcw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useNeighbourhoods } from "@/hooks/useNeighbourhoods";
import { formatEur, formatEurCompact, formatPsm } from "@/lib/format";
import type { PredictionResult } from "@/types/prediction";

const EPC_OPTIONS = ["A+", "A", "B", "C", "D", "E", "F"];
const CONDITION_OPTIONS = [
  { value: "AS_NEW", label: "As new" },
  { value: "JUST_RENOVATED", label: "Just renovated" },
  { value: "GOOD", label: "Good" },
  { value: "TO_BE_DONE_UP", label: "To refresh" },
  { value: "TO_RENOVATE", label: "To renovate" },
];

export default function WidgetPage() {
  const { data: nbhData } = useNeighbourhoods();
  const neighbourhoods = nbhData ?? [];

  const [step, setStep] = useState<1 | 2 | 3>(1);
  const [neighbourhood, setNeighbourhood] = useState("Binnenstad");
  const [propertyType, setPropertyType] = useState<"HOUSE" | "APARTMENT">("HOUSE");
  const [livableArea, setLivableArea] = useState(140);
  const [bedrooms, setBedrooms] = useState(3);
  const [epc, setEpc] = useState("C");
  const [condition, setCondition] = useState("GOOD");
  const [hasGarden, setHasGarden] = useState(true);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);

  const handleEstimate = async () => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch("/api/widget/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          neighbourhood,
          property_type: propertyType,
          livable_area: livableArea,
          bedrooms,
          energy_label: epc,
          building_condition: condition,
          has_garden: hasGarden,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.error || `Error ${resp.status}`);
      }
      setResult(data as PredictionResult);
      setStep(3);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not estimate property value.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-background text-foreground p-3 sm:p-5 flex items-start justify-center">
      <div className="w-full max-w-md rounded-xl border border-border bg-card shadow-sm p-5 space-y-4">
        <div className="flex items-center justify-between border-b border-border pb-3">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-primary">
              Ghent RE Intelligence
            </p>
            <h1 className="font-display text-lg font-bold leading-tight">Instant Ghent Fair-Value Estimator</h1>
          </div>
          <span className="text-[11px] font-semibold text-muted-foreground bg-muted px-2 py-0.5 rounded-full">
            Step {step} / 3
          </span>
        </div>

        {/* Step 1: Location & Type */}
        {step === 1 && (
          <div className="space-y-3.5">
            <div>
              <label className="block text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1">
                Ghent Neighbourhood
              </label>
              <select
                value={neighbourhood}
                onChange={(e) => setNeighbourhood(e.target.value)}
                className="w-full h-9 rounded-md border border-input bg-background px-2.5 text-sm"
              >
                {neighbourhoods.length > 0 ? (
                  neighbourhoods.map((n) => (
                    <option key={n.name} value={n.name}>
                      {n.display_name || n.name}
                    </option>
                  ))
                ) : (
                  <>
                    <option value="Binnenstad">Binnenstad</option>
                    <option value="Sint_Amandsberg">Sint-Amandsberg</option>
                    <option value="Gentbrugge">Gentbrugge</option>
                    <option value="Mariakerke">Mariakerke</option>
                    <option value="Wondelgem">Wondelgem</option>
                  </>
                )}
              </select>
            </div>

            <div>
              <label className="block text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1">
                Property Type
              </label>
              <div className="grid grid-cols-2 gap-2">
                {(["HOUSE", "APARTMENT"] as const).map((pt) => (
                  <button
                    key={pt}
                    type="button"
                    onClick={() => setPropertyType(pt)}
                    className={`py-2 rounded-md border text-sm font-medium cursor-pointer ${
                      propertyType === pt
                        ? "bg-primary text-primary-foreground border-primary"
                        : "bg-background text-foreground border-border hover:bg-muted/60"
                    }`}
                  >
                    {pt === "HOUSE" ? "House" : "Apartment"}
                  </button>
                ))}
              </div>
            </div>

            <Button className="w-full gap-1.5" onClick={() => setStep(2)}>
              Next: Property Specs <ArrowRight className="w-4 h-4" />
            </Button>
          </div>
        )}

        {/* Step 2: Specs */}
        {step === 2 && (
          <div className="space-y-3.5">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1">
                  Livable Area (m²)
                </label>
                <input
                  type="number"
                  min={25}
                  max={600}
                  value={livableArea}
                  onChange={(e) => setLivableArea(Number(e.target.value) || 0)}
                  className="w-full h-9 rounded-md border border-input bg-background px-2.5 text-sm tabular-nums"
                />
              </div>
              <div>
                <label className="block text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1">
                  Bedrooms
                </label>
                <input
                  type="number"
                  min={0}
                  max={10}
                  value={bedrooms}
                  onChange={(e) => setBedrooms(Number(e.target.value) || 0)}
                  className="w-full h-9 rounded-md border border-input bg-background px-2.5 text-sm tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="block text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1">
                  EPC Label
                </label>
                <select
                  value={epc}
                  onChange={(e) => setEpc(e.target.value)}
                  className="w-full h-9 rounded-md border border-input bg-background px-2.5 text-sm"
                >
                  {EPC_OPTIONS.map((lbl) => (
                    <option key={lbl} value={lbl}>
                      EPC {lbl}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1">
                  Condition
                </label>
                <select
                  value={condition}
                  onChange={(e) => setCondition(e.target.value)}
                  className="w-full h-9 rounded-md border border-input bg-background px-2.5 text-sm"
                >
                  {CONDITION_OPTIONS.map((c) => (
                    <option key={c.value} value={c.value}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <label className="inline-flex items-center gap-2 text-xs text-foreground cursor-pointer select-none">
              <input
                type="checkbox"
                checked={hasGarden}
                onChange={(e) => setHasGarden(e.target.checked)}
                className="rounded border-input accent-[var(--color-primary)] w-3.5 h-3.5"
              />
              Has garden
            </label>

            {error && <p className="text-xs text-negative">{error}</p>}

            <div className="flex gap-2">
              <Button variant="outline" className="gap-1" onClick={() => setStep(1)}>
                <ArrowLeft className="w-3.5 h-3.5" /> Back
              </Button>
              <Button className="flex-1 gap-1.5" onClick={handleEstimate} disabled={loading}>
                <Calculator className="w-4 h-4" />
                {loading ? "Estimating..." : "Get Fair Value"}
              </Button>
            </div>
          </div>
        )}

        {/* Step 3: Result */}
        {step === 3 && result && (
          <div className="space-y-4">
            <div className="rounded-lg border border-primary/35 bg-primary/5 p-4 text-center space-y-1">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-primary">
                Phase-7 Fair Value Estimate
              </p>
              <p className="font-display text-3xl font-bold tabular-nums">
                {formatEur(result.prediction.predicted_price)}
              </p>
              {result.prediction.low_eur != null && result.prediction.high_eur != null && (
                <p className="text-xs text-muted-foreground tabular-nums">
                  80% fair range: {formatEurCompact(result.prediction.low_eur)} –{" "}
                  {formatEurCompact(result.prediction.high_eur)}
                </p>
              )}
              {livableArea > 0 && (
                <p className="text-[11px] text-muted-foreground tabular-nums">
                  {formatPsm(Math.round(result.prediction.predicted_price / livableArea))} · {neighbourhood.replace(/_/g, " ")}
                </p>
              )}
            </div>

            <div className="flex items-center justify-between gap-2">
              <Button
                variant="outline"
                size="sm"
                className="gap-1.5 text-xs"
                onClick={() => {
                  setResult(null);
                  setStep(1);
                }}
              >
                <RotateCcw className="w-3.5 h-3.5" /> Estimate another
              </Button>
              <a
                href="/predict"
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs font-semibold text-primary hover:underline"
              >
                Open full analyzer →
              </a>
            </div>
          </div>
        )}

        <p className="text-[10px] text-muted-foreground text-center pt-1 border-t border-border/60">
          Powered by Ghent RE Intelligence · Agency-Blind Phase-7 AVM
        </p>
      </div>
    </div>
  );
}
