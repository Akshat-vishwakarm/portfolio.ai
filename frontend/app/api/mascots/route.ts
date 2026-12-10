import { NextResponse } from "next/server";
import { discoverMascotImages } from "@/lib/mascots";

export const dynamic = "force-dynamic";

export async function GET() {
  const images = discoverMascotImages();
  return NextResponse.json({
    count: images.length,
    images,
  });
}
