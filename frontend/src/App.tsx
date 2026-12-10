import * as React from "react";
import { Layers, Moon, Settings, Sun } from "lucide-react";
import { SettingsPage } from "@/components/SettingsPage";
import { UploadWorkspace } from "@/components/UploadWorkspace";
import { Button } from "@/components/ui/button";

type View = "home" | "settings";

function useTheme() {
  const [dark, setDark] = React.useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    const saved = localStorage.getItem("studio-theme");
    if (saved === "dark") return true;
    if (saved === "light") return false;
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  });

  React.useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    localStorage.setItem("studio-theme", dark ? "dark" : "light");
  }, [dark]);

  return { dark, toggle: () => setDark((d) => !d) };
}

export default function App() {
  const [view, setView] = React.useState<View>("home");
  const { dark, toggle } = useTheme();

  return (
    <div className="flex min-h-screen flex-col bg-background text-foreground">
      {/* Minimalist Top Bar */}
      <header className="sticky top-0 z-40 border-b border-border/60 bg-background/80 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-4xl items-center justify-between px-4 sm:px-6">
          <button
            type="button"
            onClick={() => setView("home")}
            className="inline-flex items-center gap-2.5 text-sm font-semibold tracking-tight text-foreground hover:opacity-80 transition-opacity cursor-pointer"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-xs">
              <Layers className="h-4 w-4" />
            </span>
            <span>闪卡工坊</span>
          </button>

          <div className="flex items-center gap-1.5">
            <Button
              type="button"
              variant="ghost"
              size="icon"
              onClick={toggle}
              aria-label={dark ? "切换到浅色模式" : "切换到深色模式"}
            >
              {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </Button>

            <Button
              type="button"
              variant={view === "settings" ? "secondary" : "ghost"}
              size="sm"
              onClick={() => setView((v) => (v === "settings" ? "home" : "settings"))}
              className="gap-1.5"
            >
              <Settings className="h-4 w-4" />
              <span>设置</span>
            </Button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1">
        {view === "home" ? (
          <UploadWorkspace onOpenSettings={() => setView("settings")} />
        ) : (
          <SettingsPage onBack={() => setView("home")} />
        )}
      </main>
    </div>
  );
}
