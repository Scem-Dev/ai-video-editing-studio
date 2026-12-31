import type { Metadata } from "next";
import "./globals.css";
import { ApiKeyGuardian } from "@/components/ApiKeyManager";

export const metadata: Metadata = {
  title: "AI Video Editing Studio",
  description: "Modular AI-driven talking-head video editing pipeline with human-in-the-loop approval and self-review.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-indigo-500/30 selection:text-indigo-100">
        <ApiKeyGuardian />
        {children}
      </body>
    </html>
  );
}
