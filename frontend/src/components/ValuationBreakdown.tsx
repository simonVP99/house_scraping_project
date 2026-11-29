import { useState } from "react";
import {
  CheckCircle2,
  CircleDashed,
  Compass,
  Cpu,
  Layers,
  MapPin,
  ShieldAlert,
  Sparkles,
  Trees,
} from "lucide-react";
import type {
  EnsembleBreakdown,
  EnvironmentSnapshot,
  ValuationNarrative,
} from "../types/prediction";
import { formatEur, formatEurCompact, formatEurSigned, formatPsm } from "../lib/format";

interface Props {
  predictedPrice: number;
  askingPrice?: number | null;
  energyLabel?: string | null;
  livableArea?: number | null;
  narrative?: ValuationNarrative | null;
  ensemble?: EnsembleBreakdown | null;
  environment?: EnvironmentSnapshot | null;
}

/**
 * Comprehensive "How & Why" Explainability Panel for Single Predictions.
 * Shows:
 *   1. Executive Why-summary & 4-stage pipeline provenance (what signals fired)
 *   2. Lean-5 Ensemble Agreement chart (all 5 model votes + weights + spread)
 *   3. Location & Open-Data Signals (Mobiscore, GRB parcel/footprint, air/noise, local €/m²)
 *   4. Flanders Buyer Math (2% vs 12% registration duty + notary + EPC E/F reno buffer)
 */
export default function ValuationBreakdown({
  predictedPrice,
  askingPrice,
  energyLabel,
  livableArea,
  narrative,
  ensemble,
  environment,
}: Props) {
  const [dutyRate, setDutyRate] = useState<0.02 | 0.12>(0.02);
  const [costBasis, setCostBasis] = useState<"asking" | "fair">(
    askingPrice ? "asking" : "fair",
  );

  const effectiveBasis = costBasis === "asking" && askingPrice ? askingPrice : predictedPrice;
  const regDuty = Math.round(effectiveBasis * dutyRate);
  // Indicative Belgian notary + deed fees (~€4,000 + 0.65% declining marginal)
  const notaryFees = Math.round(3500 + Math.min(effectiveBasis, 500_000) * 0.006);
  const isRenoObligation = energyLabel === "E" || energyLabel === "F" || energyLabel === "G";
  const area = livableArea && livableArea > 0 ? livableArea : 130;
  // Rough Flanders EPC E/F -> D energy upgrade buffer (~€300/m², min €25k)
  const epcBuffer = isRenoObligation ? Math.max(25_000, Math.round((area * 300) / 5000) * 5000) : 0;
  const totalAllIn = effectiveBasis + regDuty + notaryFees;

  const hasEnv = Boolean(
    environment &&
      (environment.mobiscore != null ||
        environment.sp_same_type_idw_psqm_k15 != null ||
        environment.grb_parcel_m2 != null),
  );

  return (
    <div className="space-y-6">
      {/* 1. How & Why Narrative + Pipeline Provenance */}
      {narrative && (
        <section
          aria-label="How and why this valuation was calculated"
          className="rounded-xl border border-border bg-card p-5 space-y-4"
        >
          <div className="flex items-start gap-2.5">
            <Sparkles className="w-4 h-4 text-primary shrink-0 mt-1" />
            <div className="space-y-1.5 min-w-0">
              <p className="text-[11px] font-semibold uppercase tracking-widest text-muted-foreground">
                Why This Valuation · Plain-English Breakdown
              </p>
              <p className="text-sm sm:text-base font-medium text-foreground leading-snug">
                {narrative.headline}
              </p>
              {narrative.why_bullets.length > 0 && (
                <ul className="space-y-1 pt-1 text-xs text-muted-foreground">
                  {narrative.why_bullets.map((b, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="text-primary font-bold select-none">•</span>
                      <span>{b}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>

          {/* 4-Stage Pipeline Provenance Strip */}
          {narrative.pipeline_steps.length > 0 && (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 pt-3 border-t border-border/70">
              {narrative.pipeline_steps.map((step, i) => (
                <div
                  key={step.stage}
                  className={`rounded-lg border px-3 py-2.5 space-y-1 ${
                    step.active
                      ? "border-border bg-muted/35"
                      : "border-dashed border-border/70 bg-muted/15 opacity-75"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
                      {i + 1}. {step.stage}
                    </span>
                    {step.active ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-positive shrink-0" />
                    ) : (
                      <CircleDashed className="w-3.5 h-3.5 text-muted-foreground shrink-0" />
                    )}
                  </div>
                  <p className="text-[11px] text-foreground/90 leading-snug">{step.detail}</p>
                </div>
              ))}
            </div>
          )}
        </section>
      )}

      {/* 2. Model Agreement (Lean-5 Ensemble Breakdown) + Flanders Buyer Math side-by-side */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {ensemble && ensemble.members.length > 0 && (
          <section
            aria-label="5-model ensemble votes"
            className="rounded-xl border border-border bg-card p-5 space-y-4"
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-1.5">
                  <Layers className="w-4 h-4 text-primary" />
                  <h3 className="font-display text-base font-semibold">
                    How the 5 Models Voted
                  </h3>
                </div>
                <p className="text-xs text-muted-foreground mt-0.5">
                  {ensemble.agreement.summary}
                </p>
              </div>
              <span
                className={`text-[11px] font-semibold px-2.5 py-0.5 rounded-full border tabular-nums ${
                  ensemble.agreement.tier === "high"
                    ? "bg-positive/10 text-positive border-positive/25"
                    : ensemble.agreement.tier === "moderate"
                      ? "bg-primary/10 text-primary border-primary/25"
                      : "bg-warning/10 text-warning border-warning/30"
                }`}
              >
                {ensemble.agreement.label} · ±{ensemble.spread_pct}% span
              </span>
            </div>

            <EnsembleDotBars
              ensemble={ensemble}
              predictedPrice={predictedPrice}
              askingPrice={askingPrice}
            />

            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-border/70 text-[11px] text-muted-foreground tabular-nums">
              <span>
                Model range:{" "}
                <strong className="text-foreground">
                  {formatEurCompact(ensemble.min_eur)} – {formatEurCompact(ensemble.max_eur)}
                </strong>{" "}
                (spread {formatEur(ensemble.spread_eur)})
              </span>
              <span>Huber-stacked blend</span>
            </div>
          </section>
        )}

        {/* 3. Flanders Buyer Cost Calculator */}
        <section
          aria-label="Flanders buyer cost estimate"
          className="rounded-xl border border-border bg-card p-5 space-y-4 flex flex-col justify-between"
        >
          <div className="space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-1.5">
                  <Cpu className="w-4 h-4 text-primary" />
                  <h3 className="font-display text-base font-semibold">
                    Flanders All-In Purchase Cost
                  </h3>
                </div>
                <p className="text-xs text-muted-foreground mt-0.5">
                  Indicative registration duty & notary deed fees in Ghent
                </p>
              </div>

              <div className="inline-flex rounded-md bg-muted p-0.5 border border-border/60 text-[11px]">
                <button
                  type="button"
                  onClick={() => setDutyRate(0.02)}
                  className={`px-2 py-0.5 rounded font-medium cursor-pointer transition-colors ${
                    dutyRate === 0.02
                      ? "bg-card text-foreground shadow-xs"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  2% Primary Home
                </button>
                <button
                  type="button"
                  onClick={() => setDutyRate(0.12)}
                  className={`px-2 py-0.5 rounded font-medium cursor-pointer transition-colors ${
                    dutyRate === 0.12
                      ? "bg-card text-foreground shadow-xs"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  12% Investment
                </button>
              </div>
            </div>

            {askingPrice != null && (
              <div className="flex items-center gap-2 text-xs">
                <span className="text-muted-foreground">Base price:</span>
                <button
                  type="button"
                  onClick={() => setCostBasis("asking")}
                  className={`px-2 py-0.5 rounded border text-xs cursor-pointer transition-colors ${
                    costBasis === "asking"
                      ? "border-primary bg-primary/10 text-primary font-medium"
                      : "border-border text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Asking ({formatEurCompact(askingPrice)})
                </button>
                <button
                  type="button"
                  onClick={() => setCostBasis("fair")}
                  className={`px-2 py-0.5 rounded border text-xs cursor-pointer transition-colors ${
                    costBasis === "fair"
                      ? "border-primary bg-primary/10 text-primary font-medium"
                      : "border-border text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Fair Value ({formatEurCompact(predictedPrice)})
                </button>
              </div>
            )}

            <div className="space-y-1.5 text-xs tabular-nums pt-1">
              <div className="flex justify-between">
                <span className="text-muted-foreground">
                  Purchase price ({costBasis === "asking" && askingPrice ? "asking" : "fair value"})
                </span>
                <span className="font-medium text-foreground">{formatEur(effectiveBasis)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted-foreground">
                  Flemish registration duty ({Math.round(dutyRate * 100)}%)
                </span>
                <span className="font-medium text-foreground">+ {formatEur(regDuty)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-muted-foreground">Notary, deed & admin (est.)</span>
                <span className="font-medium text-foreground">+ {formatEur(notaryFees)}</span>
              </div>
              <div className="flex justify-between pt-2 border-t border-border/70 text-sm font-semibold">
                <span className="text-foreground">Estimated cash + mortgage total</span>
                <span className="text-primary">{formatEur(totalAllIn)}</span>
              </div>
            </div>
          </div>

          {isRenoObligation ? (
            <div className="rounded-lg border border-warning/35 bg-warning/8 px-3 py-2 text-xs flex items-start gap-2">
              <ShieldAlert className="w-4 h-4 text-warning shrink-0 mt-0.5" />
              <p className="text-muted-foreground leading-snug">
                <strong className="text-warning">Flanders Renovation Obligation (EPC {energyLabel}):</strong>{" "}
                Must reach at least EPC D within 5 years of purchase. Budget an extra{" "}
                <strong className="text-foreground">~{formatEurCompact(epcBuffer)}</strong>{" "}
                (all-in ~{formatEur(totalAllIn + epcBuffer)}).
              </p>
            </div>
          ) : (
            <p className="text-[11px] text-muted-foreground">
              Indicative Flanders rates (2025+ 2% sole-residence rate). Excludes mortgage deed costs (~€4k–€6k if financing).
            </p>
          )}
        </section>
      </div>

      {/* 4. Open-Data Location & Cadastral (GRB) Signals */}
      {hasEnv && environment && (
        <section
          aria-label="Location and open data signals"
          className="rounded-xl border border-border bg-card p-5 space-y-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-1.5">
                <MapPin className="w-4 h-4 text-primary" />
                <h3 className="font-display text-base font-semibold">
                  Location, Cadastral & Open-Data Context
                </h3>
              </div>
              <p className="text-xs text-muted-foreground mt-0.5">
                Automatically enriched from Flanders GRB cadastre, Statbel, Mobiscore, VMM air quality & Ghent spatial priors
              </p>
            </div>

            <div className="flex flex-wrap gap-1.5 text-[11px]">
              {environment.in_lez && (
                <span className="px-2 py-0.5 rounded-full bg-warning/10 text-warning border border-warning/25 font-medium">
                  Low-Emission Zone (LEZ)
                </span>
              )}
              {environment.in_kotzone && (
                <span className="px-2 py-0.5 rounded-full bg-muted text-muted-foreground border border-border font-medium">
                  Student / Kot Zone
                </span>
              )}
              {environment.protected_monument && (
                <span className="px-2 py-0.5 rounded-full bg-warning/10 text-warning border border-warning/25 font-medium">
                  Protected Monument
                </span>
              )}
              {environment.heritage_inventory && !environment.protected_monument && (
                <span className="px-2 py-0.5 rounded-full bg-primary/10 text-primary border border-primary/25 font-medium">
                  Heritage Inventory
                </span>
              )}
              {environment.parking_zone && (
                <span className="px-2 py-0.5 rounded-full bg-muted text-foreground border border-border font-medium">
                  Parking: {environment.parking_zone}
                </span>
              )}
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs tabular-nums">
            {environment.mobiscore != null && (
              <EnvTile
                icon={<Compass className="w-3.5 h-3.5 text-primary" />}
                label="Mobiscore"
                value={`${environment.mobiscore.toFixed(1)} / 10`}
                sub={environment.transit_stops_400m != null ? `${environment.transit_stops_400m} stops <400m` : undefined}
              />
            )}
            {environment.sp_same_type_idw_psqm_k15 != null && (
              <EnvTile
                label="Nearby Same-Type"
                value={formatPsm(environment.sp_same_type_idw_psqm_k15)}
                sub={
                  environment.sp_dist_10nn_m != null
                    ? `10-NN ~${environment.sp_dist_10nn_m >= 1000 ? `${(environment.sp_dist_10nn_m / 1000).toFixed(1)} km` : `${environment.sp_dist_10nn_m} m`}`
                    : undefined
                }
              />
            )}
            {environment.dist_center_km != null && (
              <EnvTile
                label="Center / Station"
                value={`${environment.dist_center_km.toFixed(1)} km`}
                sub={
                  environment.dist_sint_pieters_km != null
                    ? `Gent-SP ${environment.dist_sint_pieters_km.toFixed(1)} km`
                    : undefined
                }
              />
            )}
            {environment.grb_parcel_m2 != null && (
              <EnvTile
                label="GRB Parcel / Footpr."
                value={`${environment.grb_parcel_m2} m²`}
                sub={
                  environment.grb_footprint_m2 != null
                    ? `Footprint ${environment.grb_footprint_m2} m²${environment.grb_implied_floors ? ` · ~${environment.grb_implied_floors} fl` : ""}`
                    : undefined
                }
              />
            )}
            {environment.dist_park_m != null && (
              <EnvTile
                icon={<Trees className="w-3.5 h-3.5 text-positive" />}
                label="Nearest Park / School"
                value={`${environment.dist_park_m} m`}
                sub={environment.dist_school_m != null ? `School ${environment.dist_school_m} m` : undefined}
              />
            )}
            {environment.sector_median_income != null && (
              <EnvTile
                label="Sector Income"
                value={formatEurCompact(environment.sector_median_income)}
                sub={environment.no2_ugm3 != null ? `NO₂ ${environment.no2_ugm3} µg/m³` : undefined}
              />
            )}
          </div>
        </section>
      )}
    </div>
  );
}

function EnvTile({
  icon,
  label,
  value,
  sub,
}: {
  icon?: React.ReactNode;
  label: string;
  value: string;
  sub?: string;
}) {
  return (
    <div className="rounded-lg border border-border/70 bg-muted/25 px-3 py-2 space-y-0.5">
      <div className="flex items-center gap-1 text-[10px] uppercase tracking-wider text-muted-foreground">
        {icon}
        <span className="truncate">{label}</span>
      </div>
      <p className="font-semibold text-foreground text-sm">{value}</p>
      {sub && <p className="text-[11px] text-muted-foreground truncate">{sub}</p>}
    </div>
  );
}

function EnsembleDotBars({
  ensemble,
  predictedPrice,
  askingPrice,
}: {
  ensemble: EnsembleBreakdown;
  predictedPrice: number;
  askingPrice?: number | null;
}) {
  const vals = [
    ...ensemble.members.map((m) => m.predicted_eur),
    predictedPrice,
    ...(askingPrice != null ? [askingPrice] : []),
  ];
  const rawMin = Math.min(...vals);
  const rawMax = Math.max(...vals);
  const pad = Math.max((rawMax - rawMin) * 0.14, 12_000);
  const lo = rawMin - pad;
  const hi = rawMax + pad;
  const span = Math.max(hi - lo, 1);
  const toPct = (v: number) => Math.max(2, Math.min(98, ((v - lo) / span) * 100));

  const ensPct = toPct(predictedPrice);

  return (
    <div className="space-y-2.5">
      {ensemble.members.map((m) => {
        const mpct = toPct(m.predicted_eur);
        const left = Math.min(mpct, ensPct);
        const width = Math.max(1.5, Math.abs(mpct - ensPct));
        const isAbove = m.delta_vs_ensemble_eur >= 0;

        return (
          <div key={m.key} className="space-y-1">
            <div className="flex items-baseline justify-between gap-2 text-xs">
              <div className="min-w-0 truncate">
                <span className="font-medium text-foreground">{m.label}</span>
                <span className="text-[11px] text-muted-foreground ml-1.5">
                  ({m.weight_pct}% wt)
                </span>
              </div>
              <div className="shrink-0 tabular-nums flex items-center gap-2">
                <span className="font-semibold text-foreground">{formatEur(m.predicted_eur)}</span>
                <span
                  className={`text-[11px] w-16 text-right ${
                    Math.abs(m.delta_vs_ensemble_eur) < 1000
                      ? "text-muted-foreground"
                      : isAbove
                        ? "text-positive"
                        : "text-negative"
                  }`}
                >
                  {formatEurSigned(m.delta_vs_ensemble_eur)}
                </span>
              </div>
            </div>
            <div className="relative h-2 rounded-full bg-muted/70">
              {/* Ensemble center line */}
              <div
                className="absolute -top-0.5 -bottom-0.5 w-0.5 bg-primary/70 z-10"
                style={{ left: `${ensPct}%` }}
                title={`Ensemble: ${formatEur(predictedPrice)}`}
              />
              {/* Deviation segment */}
              <div
                className={`absolute top-0 bottom-0 rounded-full ${
                  isAbove ? "bg-positive/40" : "bg-negative/40"
                }`}
                style={{ left: `${left}%`, width: `${width}%` }}
              />
              {/* Model dot */}
              <div
                className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2.5 h-2.5 rounded-full bg-foreground border-2 border-card z-20"
                style={{ left: `${mpct}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
