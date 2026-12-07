/// <reference types="vite/client" />

interface ImportMetaEnv {
  // Which tool's UI to mount, injected by the engine when it launches the dev
  // server (e.g. "manual"). Absent for a standalone `npm run dev`.
  readonly VITE_TOOL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

// BokehJS's prebuilt ES-module bundle (lib/bokeh.ts), which ships no
// declarations of its own: its default export is the Bokeh namespace.
declare module '@bokeh/bokehjs/build/js/bokeh.esm.min.js' {
  const Bokeh: unknown;
  export default Bokeh;
}
