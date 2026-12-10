---
name: "Akshat AI — Monochromatic Editorial"
description: "Strictly monochromatic white, black, and grey design system for Akshat AI Personal Portfolio Chatbot, inspired by minimalist ChatGPT and modern editorial developer portfolios."
---

## Overview

Akshat AI is a personal AI portfolio assistant designed with a strictly monochromatic, distraction-free editorial aesthetic. The interface pairs crisp white surfaces, near-black typography, and whisper-quiet grey borders to keep full focus on the conversation while leaving the right side of the desktop canvas completely open for a future animated character.

- **Brand Personality:** Intelligent, direct, calm, and technical—like a well-typeset developer portfolio paired with a modern AI assistant.
- **Design Style:** Minimalism & Editorial Modernism—generous whitespace, hairline borders, high-contrast neutral typography, and zero decorative clutter.

## Colors

The palette is strictly monochromatic using only white, black, and neutral grey shades. Colorful accents, purple gradients, glowing effects, and colored message bubbles are explicitly forbidden.

- **Primary (`#111111`):** Used for primary interactive controls such as the send button, active/primary actions like "Complete Profile Summary", and high-emphasis dark elements.
- **Surface (`#FFFFFF`):** Primary canvas background across both the chat zone and the empty character zone.
- **Surface Container (`#F5F5F5`):** Secondary background for user message blocks, suggested-question pills, source document chips, and the message input container.
- **On Surface (`#171717`):** Primary reading text for AI responses, headings, and input text.
- **On Surface Variant (`#737373`):** Secondary metadata, subtitles, timestamps, model indicators, and placeholder text.
- **Outline Variant (`#E5E5E5`):** Hairline 1px borders for the chat header, input container, suggested-question chips, and subtle section dividers.

```yaml
colors:
  primary: "#111111"
  on-primary: "#FFFFFF"
  secondary: "#F5F5F5"
  on-secondary: "#171717"
  surface: "#FFFFFF"
  on-surface: "#171717"
  surface-container: "#F5F5F5"
  on-surface-container: "#171717"
  surface-container-high: "#EBEBEB"
  on-surface-container-high: "#171717"
  on-surface-variant: "#737373"
  outline: "#D4D4D4"
  outline-variant: "#E5E5E5"
```

## Typography

A clean, modern technical pairing: **Alatsi** for crisp geometric headings and brand titles, **Instrument Sans** for highly legible conversational prose and UI controls, and **Source Code Pro** for source markdown filenames (`about.md`) and model identifiers (`gemini-3.5-flash-lite`).

```yaml
typography:
  headline-md:
    fontFamily: "Alatsi"
    fontSize: 20px
    fontWeight: 400
    lineHeight: 28px
    letterSpacing: -0.02em
  headline-sm:
    fontFamily: "Alatsi"
    fontSize: 16px
    fontWeight: 400
    lineHeight: 24px
    letterSpacing: -0.01em
  title-sm:
    fontFamily: "Instrument Sans"
    fontSize: 15px
    fontWeight: 600
    lineHeight: 22px
  body-md:
    fontFamily: "Instrument Sans"
    fontSize: 15px
    fontWeight: 400
    lineHeight: 24px
  body-sm:
    fontFamily: "Instrument Sans"
    fontSize: 13px
    fontWeight: 400
    lineHeight: 20px
  label-md:
    fontFamily: "Instrument Sans"
    fontSize: 13px
    fontWeight: 500
    lineHeight: 18px
  label-sm:
    fontFamily: "Instrument Sans"
    fontSize: 12px
    fontWeight: 500
    lineHeight: 16px
  mono-sm:
    fontFamily: "Source Code Pro"
    fontSize: 12px
    fontWeight: 400
    lineHeight: 16px
```

## Layout & Spacing

The desktop layout uses a strict two-zone asymmetric split with no sidebar:
- **Left Zone (60% width on desktop):** Holds the entire AI chat interface (header, scrollable conversation stream, suggested questions row, and fixed-bottom composer), aligned toward the left with a comfortable reading max-width (`720px`).
- **Right Zone (40% width on desktop):** Completely empty white (`#FFFFFF`) space reserved for a future animated 2D character. Hidden on mobile viewports.
- **Responsive Behavior:** On tablet, the chat stays left-aligned while preserving open space on the right. On mobile, the chat occupies 100% width, suggested-question chips scroll horizontally in a single row, and the input composer remains anchored at the bottom.

```yaml
spacing:
  gutter-xs: 4px
  gutter-sm: 8px
  gutter-md: 12px
  gutter-lg: 16px
  gutter-xl: 24px
  section: 32px
  page-margin: 32px
```

## Elevation & Depth

Flat editorial hierarchy with zero drop shadows, zero blur/glassmorphism, and zero glow effects. Depth and separation are communicated strictly through whitespace, subtle `#F5F5F5` surface fills, and `1px` hairline `#E5E5E5` borders.

## Shapes

Clean, restrained corner radii: pills (`9999px`) for compact suggested-question buttons, source chips, and the circular send button; `16px` (`lg`) for the wide multiline chat input container; and `12px` (`md`) for user message containers.

```yaml
rounded:
  sm: 6px
  DEFAULT: 8px
  md: 12px
  lg: 16px
  full: 9999px
```

## Motion & Micro-interaction

Instant, understated feedback on hover and click states (`120ms` color/background transitions). No decorative animations, pulsing dots, or layout-shifting transitions.

```yaml
motion:
  state-change:
    duration: 120ms
    delay: 0ms
    timingFunction: ease-out
```

## Voice & Content Strategy

- **Tone:** Clear, intelligent, direct personal assistant—conversational yet structured with scannable headings and concise bullet points.
- **Capitalisation:** Sentence case for prompts and conversational text; Title Case for brand name (`Akshat AI`) and action buttons (`Clear Chat`, `Complete Profile Summary`).
- **Do's and Don'ts:**
  - **Do** keep the right 40% zone completely empty—no cards, text, patterns, or placeholders.
  - **Do** use only `#FFFFFF`, `#F5F5F5`, `#171717`, `#737373`, `#E5E5E5`, `#111111`, and neutral grey shades.
  - **Don't** include any left sidebar, previous conversations list, or purple/colorful gradients.

## Components

Component implementations live as individual HTML sticker sheet files in
`components/`. Each file contains the canonical, styled HTML components with
`<!-- COMPONENT: name -->` comment markers. Read each file before use.

- **Button** → `@components/button.html` — `button-primary`, `button-icon`, `button-with-icon`
- **Chip** → `@components/chip.html` — `chip-action`, `chip-input`, `chip-with-icon`
- **Input Field** → `@components/input-field.html` — `input-field-text`, `input-field-icon`
- **Typography** → `@components/typography.html` — `typography-display`, `typography-body`, `typography-label`
