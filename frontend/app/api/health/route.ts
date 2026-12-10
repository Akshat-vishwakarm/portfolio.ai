import { NextResponse } from "next/server";

export async function GET() {
  const apiUrl = (
    process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
  ).replace(/\/+$/, "");

  try {
    const res = await fetch(`${apiUrl}/health`, { cache: "no-store" });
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
