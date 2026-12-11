import { useSyncExternalStore } from "react";
import { getOnDeviceState, subscribeOnDevice } from "../lib/onDevice";

export const useOnDevice = () => useSyncExternalStore(subscribeOnDevice, getOnDeviceState);
