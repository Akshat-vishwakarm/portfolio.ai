import type { Metadata } from "next";
import { Alatsi, Instrument_Sans, Source_Code_Pro } from "next/font/google";
import "./globals.css";

const alatsi = Alatsi({
  weight: "400",
  subsets: ["latin"],
  variable: "--font-alatsi",
  display: "swap",
});

const instrumentSans = Instrument_Sans({
  weight: ["400", "500", "600", "700"],
  subsets: ["latin"],
  variable: "--font-instrument-sans",
  display: "swap",
});

const sourceCodePro = Source_Code_Pro({
  weight: ["400", "500"],
  subsets: ["latin"],
  variable: "--font-source-code-pro",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Portfolio.AI — Interactive AI Portfolio of Akshat Vishwakarma",
  description:
    "An interactive AI-powered portfolio for Akshat Vishwakarma, grounded in his Markdown knowledge base using Retrieval-Augmented Generation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${alatsi.variable} ${instrumentSans.variable} ${sourceCodePro.variable}`}
    >
      <head>
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=block"
        />
      </head>
      <body className="bg-surface text-on-surface font-body antialiased selection:bg-primary selection:text-on-primary">
        {children}
      </body>
    </html>
  );
}
