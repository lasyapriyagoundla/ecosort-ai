import { createContext, useContext } from "react";
import type { Bin } from "./lib/types";

export const BinsContext = createContext<Bin[]>([]);
export const useBins = () => useContext(BinsContext);
export const RefreshBinsContext = createContext<() => Promise<void>>(async () => {});
export const useRefreshBins = () => useContext(RefreshBinsContext);
