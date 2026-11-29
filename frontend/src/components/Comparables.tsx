import { useState } from "react";
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from "@/components/ui/table";
import type { Comparable, ComparablesData, Differentiator } from "../types/prediction";
import { formatEur, formatEurCompact, formatPsm, formatCondition, formatNeighbourhood } from "../lib/format";
import { useTableSort, sortGlyph } from "../hooks/useTableSort";
import { usePropertyDossier } from "../hooks/useInsights";

type CompSortKey = "price_k" | "price_per_sqm" | "livable_area" | "bedrooms" | "condition" | "energy_label" | "age" | "distance_m" | "date";

const EPC_RANK: Record<string, number> = { F: 0, E: 1, D: 2, C: 3, B: 4, A: 5, "A+": 6, "A++": 7 };

const COMP_ACCESSORS: Partial<Record<CompSortKey, (p: Comparable) => string | number | null | undefined>> = {
  energy_label: (p) => (p.energy_label ? (EPC_RANK[p.energy_label.toUpperCase()] ?? -1) : null),
  condition: (p) => formatCondition(p.condition),
};

interface Props {
  comparables: ComparablesData;
  askingPrice: number | null;
  predictedPrice?: number | null;
  livableArea?: number | null;
}

export default function Comparables({ comparables, askingPrice, predictedPrice, livableArea }: Props) {
  const {
    properties,
    median_price_k,
    median_price_per_sqm,
    price_per_sqm_distribution,
    differentiators,
    neighbourhood,
  } = comparables;

  const predictedPsm = predictedPrice && livableArea ? Math.round(predictedPrice / livableArea) : null;
  const askingPsm = askingPrice && livableArea ? Math.round(askingPrice / livableArea) : comparables.subject_price_per_sqm;
  const medianEur = median_price_k * 1000;
  const hasDistance = properties.some((p) => p.distance_m != null);
  const [selectedPid, setSelectedPid] = useState<string | null>(null);
  const { data: selectedDossier, isLoading: dossierLoading } = usePropertyDossier(selectedPid);

  const { sorted: sortedProps, sort, toggle } = useTableSort<Comparable, CompSortKey>(
    properties,
    hasDistance ? "distance_m" : "price_k",
    "asc",
    COMP_ACCESSORS,
  );

  return (
    <section aria-label="Market context and comparables" className="rounded-xl border border-border bg-card p-5 space-y-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <h3 className="font-display text-lg font-semibold">Comparable Sales Context</h3>
          <p className="text-xs text-muted-foreground mt-0.5">
            {properties.length} nearest similar properties in {formatNeighbourhood(neighbourhood)} · median {formatEur(medianEur)}
          </p>
        </div>
        {median_price_per_sqm != null && (
          <span className="text-xs font-medium text-muted-foreground tabular-nums">
            Comp median: <strong className="text-foreground">{formatPsm(median_price_per_sqm)}</strong>
          </span>
        )}
      </div>

      {/* Price/m² distribution strip showing Fair Value AND Asking Price */}
      {median_price_per_sqm != null && price_per_sqm_distribution.length > 0 && (
        <PricePerSqmScale
          predictedPsm={predictedPsm}
          askingPsm={askingPsm}
          medianPsm={median_price_per_sqm}
          distribution={price_per_sqm_distribution}
        />
      )}

      {/* Key differences vs comparables */}
      {differentiators.length > 0 && (
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-muted-foreground mb-2.5">
            Key Differences vs Comparables
          </p>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {differentiators.map((d, i) => (
              <DifferentiatorPill key={i} diff={d} />
            ))}
          </div>
        </div>
      )}

      {/* Comparable table */}
      <details className="group" open>
        <summary className="text-xs font-semibold uppercase tracking-wider text-muted-foreground hover:text-foreground cursor-pointer select-none flex items-center gap-1.5">
          <span className="text-[10px] transition-transform group-open:rotate-90">{"\u25B6"}</span>
          Comparable properties ({properties.length}) — click any row to inspect dossier
        </summary>
        <div className="mt-3 rounded-lg border border-border overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                {(
                  [
                    ["price_k", "Price", "asc"],
                    ["price_per_sqm", "€/m²", "asc"],
                    ["livable_area", "Area", "desc"],
                    ["bedrooms", "Beds", "desc"],
                    ["condition", "Condition", "asc"],
                    ["energy_label", "EPC", "desc"],
                    ["age", "Age", "asc"],
                    ["distance_m", "Distance", "asc"],
                    ["date", "Listed", "desc"],
                  ] as const
                ).map(([key, label, defDir]) => (
                  <TableHead
                    key={key}
                    onClick={() => toggle(key, defDir)}
                    className="text-xs cursor-pointer select-none hover:text-foreground transition-colors whitespace-nowrap"
                  >
                    {label}{" "}
                    <span className={`ml-0.5 text-[10px] ${sort.key === key ? "text-primary" : "opacity-35"}`}>
                      {sortGlyph(sort.key === key, sort.dir)}
                    </span>
                  </TableHead>
                ))}
                <TableHead className="text-xs text-right">Details</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {sortedProps.map((p, i) => {
                const isSelected = Boolean(p.property_id && selectedPid === p.property_id);
                return (
                  <TableRow
                    key={p.property_id || i}
                    onClick={() => p.property_id && setSelectedPid(isSelected ? null : p.property_id)}
                    className={`${p.property_id ? "cursor-pointer hover:bg-muted/40" : ""} ${isSelected ? "bg-primary/5" : ""}`}
                  >
                    <TableCell className="font-semibold text-sm tabular-nums">
                      {formatEur(p.price_k * 1000)}
                    </TableCell>
                    <TableCell className="text-sm tabular-nums text-muted-foreground">
                      {p.price_per_sqm ? formatPsm(p.price_per_sqm) : "—"}
                    </TableCell>
                    <TableCell className="text-sm tabular-nums">
                      {p.livable_area ? `${Math.round(p.livable_area)} m²` : "—"}
                    </TableCell>
                    <TableCell className="text-sm tabular-nums">{p.bedrooms ?? "—"}</TableCell>
                    <TableCell className="text-xs text-muted-foreground">{formatCondition(p.condition)}</TableCell>
                    <TableCell className="text-xs font-medium">{p.energy_label ?? "—"}</TableCell>
                    <TableCell className="text-sm tabular-nums text-muted-foreground">
                      {p.age != null ? `${Math.round(p.age)} yr` : "—"}
                    </TableCell>
                    <TableCell className="text-xs tabular-nums text-muted-foreground whitespace-nowrap">
                      {p.distance_m != null
                        ? p.distance_m >= 1000
                          ? `${(p.distance_m / 1000).toFixed(1)} km`
                          : `${p.distance_m} m`
                        : "—"}
                    </TableCell>
                    <TableCell className="text-xs tabular-nums text-muted-foreground whitespace-nowrap">
                      {p.date ? p.date.slice(0, 7) : "—"}
                    </TableCell>
                    <TableCell className="text-xs text-right whitespace-nowrap" onClick={(e) => e.stopPropagation()}>
                      <div className="inline-flex items-center gap-2">
                        {p.property_id && (
                          <button
                            type="button"
                            onClick={() => setSelectedPid(isSelected ? null : p.property_id!)}
                            className="text-primary hover:underline font-medium cursor-pointer"
                          >
                            {isSelected ? "Hide" : "Dossier"}
                          </button>
                        )}
                        {p.url && (
                          <a
                            href={p.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="text-muted-foreground hover:text-foreground"
                            title="Open on Immoweb"
                          >
                            ↗
                          </a>
                        )}
                      </div>
                    </TableCell>
                  </TableRow>
                );
              })}
            </TableBody>
          </Table>
        </div>

        {/* Inline Comparable Dossier Drawer */}
        {selectedPid && (
          <div className="mt-3 rounded-lg border border-primary/30 bg-muted/25 p-4 space-y-3 text-xs">
            <div className="flex items-center justify-between gap-2">
              <p className="font-semibold text-foreground">
                Comparable Dossier · #{selectedPid}
              </p>
              <button
                type="button"
                onClick={() => setSelectedPid(null)}
                className="text-muted-foreground hover:text-foreground cursor-pointer"
              >
                Close ✕
              </button>
            </div>
            {dossierLoading && (
              <p className="text-muted-foreground animate-pulse">Loading comparable dossier…</p>
            )}
            {!dossierLoading && !selectedDossier && (
              <p className="text-muted-foreground">Full dossier unavailable for this historical listing.</p>
            )}
            {!dossierLoading && selectedDossier && (
              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <p className="font-semibold text-sm text-foreground">{selectedDossier.address}</p>
                    {selectedDossier.title && (
                      <p className="text-muted-foreground">{selectedDossier.title}</p>
                    )}
                  </div>
                  <div className="text-right tabular-nums">
                    <p className="font-semibold text-foreground">
                      Asking {formatEur(selectedDossier.valuation.asking_eur)} · Fair{" "}
                      {formatEur(selectedDossier.valuation.predicted_mm_eur ?? selectedDossier.valuation.predicted_tt_eur)}
                    </p>
                    {selectedDossier.valuation.delta_pct != null && (
                      <p className="text-muted-foreground">
                        Model gap: {selectedDossier.valuation.delta_pct > 0 ? "+" : ""}
                        {selectedDossier.valuation.delta_pct.toFixed(1)}%
                      </p>
                    )}
                  </div>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-1">
                  <div className="rounded bg-card border border-border/70 px-2.5 py-1.5">
                    <span className="text-[10px] uppercase text-muted-foreground block">Specs</span>
                    <span className="font-medium text-foreground">
                      {selectedDossier.structure.livable_area ?? "—"} m² ·{" "}
                      {selectedDossier.structure.bedrooms ?? "—"} bed ·{" "}
                      {selectedDossier.structure.bathrooms ?? "—"} bath
                    </span>
                  </div>
                  <div className="rounded bg-card border border-border/70 px-2.5 py-1.5">
                    <span className="text-[10px] uppercase text-muted-foreground block">Plot & Garden</span>
                    <span className="font-medium text-foreground">
                      Plot {selectedDossier.structure.property_size ?? "—"} m² · Garden{" "}
                      {selectedDossier.structure.garden_surface != null
                        ? `${selectedDossier.structure.garden_surface} m²`
                        : selectedDossier.structure.amenities.includes("Garden")
                          ? "Yes"
                          : "No"}
                    </span>
                  </div>
                  <div className="rounded bg-card border border-border/70 px-2.5 py-1.5">
                    <span className="text-[10px] uppercase text-muted-foreground block">EPC & Condition</span>
                    <span className="font-medium text-foreground">
                      EPC {selectedDossier.energy_compliance.energy_label ?? "—"} ·{" "}
                      {formatCondition(selectedDossier.structure.building_condition)}
                    </span>
                  </div>
                  <div className="rounded bg-card border border-border/70 px-2.5 py-1.5">
                    <span className="text-[10px] uppercase text-muted-foreground block">Mobiscore & KI</span>
                    <span className="font-medium text-foreground">
                      Mobi {selectedDossier.environment.mobiscore ?? "—"} · KI €
                      {selectedDossier.financial.cadastral_income ?? "—"}
                    </span>
                  </div>
                </div>
                {selectedDossier.description && (
                  <p className="text-muted-foreground line-clamp-3 leading-relaxed">
                    {selectedDossier.description}
                  </p>
                )}
              </div>
            )}
          </div>
        )}
      </details>
    </section>
  );
}

function PricePerSqmScale({
  predictedPsm,
  askingPsm,
  medianPsm,
  distribution,
}: {
  predictedPsm: number | null;
  askingPsm: number | null;
  medianPsm: number;
  distribution: number[];
}) {
  const all = [
    ...distribution,
    ...(predictedPsm != null ? [predictedPsm] : []),
    ...(askingPsm != null ? [askingPsm] : []),
  ];
  const min = Math.min(...all);
  const max = Math.max(...all);
  const pad = Math.max((max - min) * 0.06, 150);
  const lo = min - pad;
  const hi = max + pad;
  const span = Math.max(hi - lo, 1);

  const pct = (v: number) => Math.max(2, Math.min(98, ((v - lo) / span) * 100));

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-muted-foreground">
        {predictedPsm != null && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-primary inline-block" />
            Fair value: <strong className="text-foreground tabular-nums">{formatPsm(predictedPsm)}</strong>
          </span>
        )}
        {askingPsm != null && (
          <span className="inline-flex items-center gap-1.5">
            <span
              className={`w-2.5 h-2.5 rounded-full inline-block ${
                askingPsm <= (predictedPsm ?? medianPsm) ? "bg-positive" : "bg-negative"
              }`}
            />
            Asking: <strong className="text-foreground tabular-nums">{formatPsm(askingPsm)}</strong>
          </span>
        )}
        <span className="inline-flex items-center gap-1.5">
          <span className="w-2 h-2 rounded-full bg-foreground/25 inline-block" />
          12 comps (median {formatPsm(medianPsm)})
        </span>
      </div>

      <div className="relative h-7 bg-muted/60 rounded-full border border-border/60">
        {distribution.map((v, i) => (
          <div
            key={i}
            className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-2 h-2 rounded-full bg-foreground/20"
            style={{ left: `${pct(v)}%` }}
            title={formatPsm(v)}
          />
        ))}
        <div
          className="absolute top-1 bottom-1 w-0.5 bg-foreground/35 -translate-x-1/2"
          style={{ left: `${pct(medianPsm)}%` }}
          title={`Comp median ${formatPsm(medianPsm)}`}
        />
        {predictedPsm != null && (
          <div
            className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-3.5 rounded-full bg-primary border-2 border-card shadow-sm z-10"
            style={{ left: `${pct(predictedPsm)}%` }}
            title={`Fair value ${formatPsm(predictedPsm)}`}
          />
        )}
        {askingPsm != null && (
          <div
            className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-3.5 h-3.5 rounded-full border-2 border-card shadow-sm z-20 ${
              askingPsm <= (predictedPsm ?? medianPsm) ? "bg-positive" : "bg-negative"
            }`}
            style={{ left: `${pct(askingPsm)}%` }}
            title={`Asking ${formatPsm(askingPsm)}`}
          />
        )}
      </div>

      <div className="flex justify-between text-[10px] text-muted-foreground tabular-nums">
        <span>{formatEurCompact(lo)}/m²</span>
        <span>{formatEurCompact((lo + hi) / 2)}/m²</span>
        <span>{formatEurCompact(hi)}/m²</span>
      </div>
    </div>
  );
}

function DifferentiatorPill({ diff }: { diff: Differentiator }) {
  const isPositive = diff.impact === "positive";
  return (
    <div
      className={`flex items-start gap-2 rounded-lg border px-3 py-2.5 text-xs ${
        isPositive ? "border-positive/20 bg-positive/5" : "border-warning/25 bg-warning/5"
      }`}
    >
      <span className={`font-bold mt-0.5 ${isPositive ? "text-positive" : "text-warning"}`}>
        {isPositive ? "\u2191" : "\u2193"}
      </span>
      <div>
        <span className="font-semibold text-foreground">{diff.feature}: {String(diff.subject)}</span>
        <p className="text-muted-foreground mt-0.5">
          {diff.direction} than comp avg ({String(diff.comparable_avg)})
        </p>
      </div>
    </div>
  );
}
