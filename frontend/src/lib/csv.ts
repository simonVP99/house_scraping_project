/**
 * RFC-4180 CSV export helpers with UTF-8 BOM & Excel-friendly quoting (Issue #29).
 */

import type { DealItem } from "@/types/insights";

export interface ComparableExportRow {
  property_id?: string | null;
  distance_km?: number | null;
  property_type?: string | null;
  neighbourhood?: string | null;
  street?: string | null;
  postal_code?: string | null;
  price_k?: number | null;
  price_eur?: number | null;
  livable_area?: number | null;
  price_per_sqm?: number | null;
  bedrooms?: number | null;
  energy_label?: string | null;
  condition?: string | null;
  year_built?: number | null;
  date_obtained?: string | null;
}

function escapeCsvCell(val: unknown): string {
  if (val === null || val === undefined) return "";
  const s = String(val);
  if (/[",\r\n;]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

export function buildCsv(headers: string[], rows: unknown[][]): string {
  const lines = [headers.map(escapeCsvCell).join(",")];
  for (const row of rows) {
    lines.push(row.map(escapeCsvCell).join(","));
  }
  // UTF-8 BOM ensures Excel opens accented Dutch street/neighbourhood names cleanly
  return "\uFEFF" + lines.join("\r\n") + "\r\n";
}

export function triggerCsvDownload(filename: string, csvContent: string): void {
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function exportDealsCsv(deals: DealItem[], dateTag?: string | null): void {
  const headers = [
    "property_id",
    "address",
    "neighbourhood",
    "property_type",
    "seller_class",
    "agency",
    "asking_eur",
    "fair_value_eur",
    "low_80_eur",
    "high_80_eur",
    "delta_eur",
    "delta_pct",
    "band_position",
    "livable_area_m2",
    "bedrooms",
    "energy_label",
    "condition",
    "dom_days",
    "is_relisted",
    "relist_count",
    "urgency_tier",
    "p_under_option_30d",
    "p_price_cut_60d",
    "availability_status",
    "url",
  ];
  const rows = deals.map((d) => [
    d.property_id,
    d.address,
    d.neighbourhood,
    d.property_type,
    d.seller_class ?? "",
    d.agency ?? "",
    d.asking_price,
    d.predicted_price,
    d.low_eur,
    d.high_eur,
    d.delta_eur,
    d.delta_pct,
    d.band_position ?? "",
    d.livable_area ?? "",
    d.bedrooms ?? "",
    d.energy_label ?? "",
    d.condition ?? "",
    d.dom_days ?? "",
    d.is_relisted ? "true" : "false",
    d.relist_count ?? 0,
    d.urgency_tier ?? "",
    d.p_under_option_30d ?? "",
    d.p_price_cut_60d ?? "",
    d.availability_status ?? "",
    d.url,
  ]);
  const stamp = (dateTag || new Date().toISOString().slice(0, 10)).replace(/[^0-9-]/g, "");
  triggerCsvDownload(`ghent-deals-${stamp}.csv`, buildCsv(headers, rows));
}

export function exportComparablesCsv(comps: ComparableExportRow[], label = "ghent-comparables"): void {
  const headers = [
    "property_id",
    "distance_km",
    "property_type",
    "neighbourhood",
    "street",
    "postal_code",
    "price_eur",
    "livable_area_m2",
    "price_per_sqm",
    "bedrooms",
    "energy_label",
    "condition",
    "year_built",
    "date_obtained",
  ];
  const rows = comps.map((c) => {
    const priceEur = c.price_eur ?? (c.price_k != null ? Math.round(c.price_k * 1000) : "");
    const psm =
      c.price_per_sqm ??
      (typeof priceEur === "number" && c.livable_area && c.livable_area > 0
        ? Math.round(priceEur / c.livable_area)
        : "");
    return [
      c.property_id ?? "",
      c.distance_km != null ? c.distance_km.toFixed(2) : "",
      c.property_type ?? "",
      c.neighbourhood ?? "",
      c.street ?? "",
      c.postal_code ?? "",
      priceEur,
      c.livable_area ?? "",
      psm,
      c.bedrooms ?? "",
      c.energy_label ?? "",
      c.condition ?? "",
      c.year_built ?? "",
      c.date_obtained ?? "",
    ];
  });
  const slug = label.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 48) || "comparables";
  triggerCsvDownload(`${slug}-comps.csv`, buildCsv(headers, rows));
}
