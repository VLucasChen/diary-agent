import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { liveApi, makeDemoApi } from "./api";
import demoAnswers from "./demo/answers.json";
import demoEntries from "./demo/entries.json";
import type { Answer } from "./types";
import "./styles.css";

// VITE_DEMO=1 builds a page that answers from recorded data, with no server and no key.
const api =
  import.meta.env.VITE_DEMO === "1"
    ? makeDemoApi({ ...demoAnswers, answers: demoAnswers.answers as unknown as Answer[] }, demoEntries)
    : liveApi;

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App api={api} />
  </StrictMode>,
);
