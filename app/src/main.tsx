import "@fontsource-variable/schibsted-grotesk";
import "@fontsource/ibm-plex-mono/400.css";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Shell } from "./components/Shell";
import { ApiError, connect, get } from "./lib/api";
import { startLive } from "./lib/live";
import { useRoute } from "./lib/router";
import type { AppSettings } from "./lib/types";
import { BenchmarkLab } from "./pages/BenchmarkLab";
import { Comparison } from "./pages/Comparison";
import { Creator } from "./pages/Creator";
import { HardwarePage } from "./pages/HardwarePage";
import { History } from "./pages/History";
import { Leaderboard } from "./pages/Leaderboard";
import { Library } from "./pages/Library";
import { LiveTesting } from "./pages/LiveTesting";
import { Overview } from "./pages/Overview";
import { Playground } from "./pages/Playground";
import { Reports } from "./pages/Reports";
import { RunPage } from "./pages/RunPage";
import { SettingsPage } from "./pages/SettingsPage";
import "./styles/app.css";

const queries = new QueryClient({
  defaultOptions: {
    queries: {
      // The backend is on this computer and says when something changed, so there is no need to poll.
      staleTime: 30_000,
      refetchOnWindowFocus: false,
      retry: (count, error) => !(error instanceof ApiError) && count < 2,
    },
  },
});

// Without this, a file that is dropped on the window would take the place of the app.
for (const kind of ["dragover", "drop"]) addEventListener(kind, (event) => event.preventDefault());

function App() {
  const [state, setState] = useState<"starting" | "ready" | Error>("starting");
  useEffect(() => {
    let stop: (() => void) | undefined;
    connect().then(
      () => {
        stop = startLive(queries);
        setState("ready");
      },
      (error: unknown) => setState(error instanceof Error ? error : new Error(String(error))),
    );
    return () => stop?.();
  }, []);

  if (state === "starting") return <Splash title="Starting" text="The evaluation backend is getting ready." />;
  if (state instanceof Error) return <Splash title="CAS Model Lab could not start" text={state.message} />;
  return <Pages />;
}

function Splash({ title, text }: { title: string; text: string }) {
  return (
    <div className="splash">
      <img src="/cas-logo.webp" alt="CAS" width="122" height="80" />
      <h1>{title}</h1>
      <p>{text}</p>
    </div>
  );
}

// Sections in which every entry is a page of its own, so that nothing is carried over from one to the next.
const OWN_PAGES = new Set(["history", "comparison", "creator"]);

function Pages() {
  const route = useRoute();
  const settings = useQuery({ queryKey: ["settings"], queryFn: () => get<AppSettings>("/api/settings") });
  useTheme(settings.data?.theme ?? "dark");
  const [section = "overview", first, second] = route;
  return (
    <Shell active={section}>
      <Page key={OWN_PAGES.has(section) ? `${section}/${first ?? ""}` : section} section={section} first={first} second={second} route={route} />
    </Shell>
  );
}

function Page(props: { section: string; first?: string; second?: string; route: string[] }) {
  switch (props.section) {
    case "models":
      return <Library route={props.route} />;
    case "benchmark":
      return <BenchmarkLab route={props.route} />;
    case "live":
      return <LiveTesting />;
    case "playground":
      return <Playground route={props.route} />;
    case "comparison":
      return <Comparison id={props.first} />;
    case "leaderboard":
      return <Leaderboard />;
    case "creator":
      return <Creator draftId={props.first} />;
    case "history":
      return props.first ? <RunPage runId={props.first} question={props.second} /> : <History />;
    case "hardware":
      return <HardwarePage />;
    case "reports":
      return <Reports runId={props.first} />;
    case "settings":
      return <SettingsPage />;
  }
  return <Overview />;
}

function useTheme(theme: AppSettings["theme"]): void {
  useEffect(() => {
    const light = matchMedia("(prefers-color-scheme: light)");
    const apply = () => {
      document.documentElement.dataset.theme = theme === "system" ? (light.matches ? "light" : "dark") : theme;
    };
    apply();
    light.addEventListener("change", apply);
    return () => light.removeEventListener("change", apply);
  }, [theme]);
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queries}>
      <App />
    </QueryClientProvider>
  </StrictMode>,
);
