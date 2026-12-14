import demoAnswers from "../../src/demo/answers.json";
import demoEntries from "../../src/demo/entries.json";
import { makeDemoApi } from "../../src/api";
import type { Answer, Claim } from "../../src/types";

export const answers = demoAnswers.answers as unknown as Answer[];
export const physio = answers[0]; // 4 claims, the last one flagged by the judge
export const pain = answers[1]; // pain_trend numbers
export const medication = answers[2]; // abstains

export const demoApi = () => makeDemoApi({ ...demoAnswers, answers }, demoEntries);

export const claim = (over: Partial<Claim> = {}): Claim => ({
  statement: "The physio added single leg raises.",
  date: "2026-09-20",
  quote: "Physio changed the exercises to include single leg raises.",
  judge: { verdict: "supported", reason: "It says so." },
  flagged: false,
  ...over,
});
