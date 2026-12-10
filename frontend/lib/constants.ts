export interface StitchPromptButton {
  key: string;
  label: string;
  query: string;
  isPrimary?: boolean;
}

export const STITCH_SUGGESTED_PROMPTS: StitchPromptButton[] = [
  {
    key: "about",
    label: "About Me",
    query: "Tell me about yourself.",
  },
  {
    key: "projects",
    label: "My Projects",
    query:
      "Explain all my flagship projects: Radioactive, GeneGuard 2.0, Supply Guard 2.0, and RAG Portfolio AI.",
  },
  {
    key: "skills",
    label: "Technical Skills",
    query:
      "What technologies, programming languages, and AI/ML frameworks do you know?",
  },
  {
    key: "experience",
    label: "Experience",
    query:
      "Tell me about your development experience, hackathons, freelance work, and internship status.",
  },
  {
    key: "contact",
    label: "Contact / Connect",
    query: "How can someone contact you or connect with you?",
  },
];

export const COMPLETE_PROFILE_SUMMARY_PROMPT: StitchPromptButton = {
  key: "summary",
  label: "Complete Profile Summary",
  query:
    "Give me a complete summary of your background, education, technical skills, programming languages, AI/ML knowledge, projects, project architecture, development experience, hackathons, practical experience, career interests, and contact information. Organize everything into clear sections and provide a comprehensive overview.",
  isPrimary: true,
};

export const STORAGE_KEY = "akshat_ai_stitch_messages_v1";
