import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../services/api";

export function useRuntimeStatus() {
  return useQuery({
    queryKey: ["runtime-status"],
    queryFn: api.getRuntimeStatus,
    staleTime: 60_000,
    retry: 1,
  });
}

export function useUrlPrediction() {
  return useMutation({ mutationFn: api.predictFromUrl });
}

export function useFormPrediction() {
  return useMutation({ mutationFn: api.predictFromForm });
}

export function useManualPrediction() {
  return useMutation({ mutationFn: api.predictManual });
}
