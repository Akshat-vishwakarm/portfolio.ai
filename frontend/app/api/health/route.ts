import { NextResponse } from "next/server";

export async function GET() {
  const configured = (
    process.env.NEXT_PUBLIC_API_BASE_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    ""
  )
    .trim()
    .replace(/\/+$/, "");

  const apiUrl =
    configured || (process.env.NODE_ENV !== "production" ? "http://localhost:8000" : "");

  if (!apiUrl) {
    return NextResponse.json(
      {
        frontend: "ok",
        backend: "unconfigured",
        detail: "Set NEXT_PUBLIC_API_BASE_URL in Vercel environment variables.",
      },
      { status: 200 }
    );
  }

  try {
    const res = await fetch(`${apiUrl}/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) {
      return NextResponse.json(
        { frontend: "ok", backend: "degraded", statusCode: res.status },
        { status: 200 }
      );
    }
    const backendHealth = await res.json();
    return NextResponse.json({
      frontend: "ok",
      backend: backendHealth,
    });
  } catch {
    return NextResponse.json(
      { frontend: "ok", backend: "unreachable" },
      { status: 200 }
    );
  }
}
