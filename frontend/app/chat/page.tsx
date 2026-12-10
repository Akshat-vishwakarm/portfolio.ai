import { ChatInterface } from "@/components/ChatInterface";
import { discoverMascotImages } from "@/lib/mascots";

export const dynamic = "force-dynamic";

export default function ChatPage() {
  const mascotImages = discoverMascotImages();
  return <ChatInterface initialMascots={mascotImages} />;
}
