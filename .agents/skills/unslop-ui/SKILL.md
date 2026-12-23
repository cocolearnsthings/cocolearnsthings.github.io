---
name: unslop-ui
description: Review and restyle a web page, dashboard, form, demo or other UI so it does not look AI-generated. Use when the user asks to "unslop", clean up, simplify, declutter or restyle a UI, and before you show the user a new interface that you built.
---

# Unslop a UI

The person who uses the screen has one task. Find that task first. Remove everything that does not help it.

## Steps

1. **Find the project's own design system.** Look for tokens, components, a theme and a neighbouring screen. Those win over every default in this file. Change a shared component only if the user agrees.
2. **Read the rules** in this file: the preferences, the patterns to replace and the checklist.
3. **Review before you change.** List what fails. Try to remove a subtitle, a wrapper or a repeated count before you rewrite it. Keep it if the removal loses a distinction, a needed instruction, an accessible name or a way to recover.
4. **Make the changes.** Keep all behaviour that works. Product requirements, accessibility, security and data correctness win over a style rule.
5. **Check the result** in a browser at desktop width and at 375 px (see the `preview-and-test` skill). The page must not scroll sideways. Check light and dark themes if the project has both.
6. **Report.** Say what changed. Name each change that the user did not ask for, such as a renamed label or a removed number.

## What the user likes

- **Short copy.** One sentence for a subheading. One sentence for a caveat.
- **One explicit comparison.** Show the cases side by side, with a line that says what differs.
- **The expected result stated**, in bold, next to the control that starts the action.
- **Tabs for separate tasks.** Name each tab for what it does. Use an underline for the selected tab.
- **Numbers in aligned columns** with one heading row, so the eye can go down a column.
- **Sizes that come from real data.** The length of a bar or the size of a mark is a real value. Hover or select shows the raw data behind it.
- **A visible wait.** When the screen waits, show the progress or a countdown where the result will appear.
- **A compressed scale when one value hides the others.** Use the square root, not a log scale. Say so in the notes.
- **Reference text in a closed expander** ("Notes"), at the bottom.
- **Useful detail kept.** An expander that shows the real input stays.

## What the user dislikes

- **Options for design decisions.** Do not add a dropdown or checkbox for a choice that you can make. Make the choice.
- **Mode pickers.** A dropdown of scenarios hides the point. Show the one scenario that makes the point.
- **Bullet lists of caveats, tips and safety notes.** Cut them to one line or remove them.
- **A card around every section.** Use spacing and one divider. Keep a frame only for a repeated item or a real tool.
- **Middle dots or dashes between values** ("read 0 · written 12").
- **Headings that repeat** a tab name, a page title or a button label. A button says the action: "Run", not "Run experiment 1".
- **Sentences that add nothing**, and marketing words (seamless, unlock, supercharge).
- **Uppercase labels with letter spacing**, eyebrow labels above headings, and font stacks that name Segoe UI or Arial.

## Patterns to replace

Use these where the project has no stronger convention.

| Do not use | Use |
|---|---|
| Glass or frosted panels | A solid background and a subtle 1 px border |
| Gradients as background, on buttons, on text or on borders | Solid colours from the palette |
| Glow, or a shadow with a large blur | No glow. A shadow of `0 2px 8px rgba(0,0,0,0.08)` at most |
| Corners of 20 px or more, and pill buttons everywhere | 6 to 10 px for controls, 8 to 12 px at most for a frame |
| A hero section on a work screen | One clear title. Add context only if it changes what the person can do |
| A grid of metric cards as the default layout | The content first. Keep a metric only if it informs a decision |
| A chart, badge or activity feed that fills space | Nothing |
| A card around each field or section | Spacing or a divider. A frame only for a separate scope or action |
| A floating sidebar with rounded outer corners | A fixed sidebar of 240 to 260 px, a solid background and a 1 px border |
| An eyebrow label above a heading | The heading alone, with a correct heading level |
| Uppercase labels with letter spacing | Normal case. Uppercase only for a true category label |
| Serif and sans-serif mixed | One typeface family |
| Floating labels, or inputs with an animated underline | A label above the field and an outline focus ring |
| Tabs with a sliding pill | An underline or border on the selected tab |
| Zebra stripes on a table that is not dense | Clean rows and a subtle hover colour |
| A status dot made with `::before` | An inline badge or icon |
| A nav badge with no real data | No badge |
| Hover effects that move, scale or bounce | A change of colour, border or shadow only |
| Entrance animation on load, on a menu or on a dialog | No animation, or a plain fade of 100 to 200 ms |
| Mixed alignment | One predictable grid |
| Empty space to look expensive | Consistent padding of 24 to 32 px |
| A dark theme of blue-black gradient with cyan accents | A true dark background and one muted accent |

## Checklist

Apply the checks that fit the screen. Record what you did not test.

**Fit**
- The first screen is the product, not a marketing page.
- The layout helps the real workflow: scan, compare, edit, decide or navigate.
- The screen still works with real data, an empty state and long labels.
- A before-and-after comparison starts from the same data, order, filters, selection and viewport.

**Layout**
- Rows share edges: numbers align, text baselines line up, icons share an edge.
- Toolbars and sidebars keep their size in every state.
- Phone and desktop widths have explicit limits. Text does not overlap or clip.

**Components**
- The main action works, and so does a way to recover. Check the visible result and the state under it.
- Loading, disabled, selected, empty and error states keep the same dimensions.
- Inputs have visible labels, normal borders and a visible focus state.
- A simulated action is labelled as simulated and has no outside effect.

**Copy**
- The title names the task or the result. A question appears only where the person answers it.
- No prompt fragments, review notes or design reasoning in visible text.
- Related values are grouped with spacing, alignment or short labels, not with middle dots or dashes.
- Button text names the action and fits at phone width.
- Required guidance, warnings, field labels and accessible names are still there after the edit.

**Themes**
- Text, controls and focus are visible in every theme that the project supports.

**Verdict**
- Pass: the task works and each check that applies has evidence.
- Revise: a check fails or a critical interaction is not tested. Name the smallest fix.
- Ask the user: only for a product decision that the brief and the project do not settle. One focused question.

## Defaults when the project has no design system

- Font: `system-ui, sans-serif`, 14 to 16 px for body text. Monospace for code and data only.
- Colours come from CSS custom properties. Support light and dark with `prefers-color-scheme`. Pick one palette and keep to it.
- Spacing uses 4, 8, 12, 16, 24 and 32 px. Corner radius is 6 px for controls and 8 px at most for a frame. Borders are 1 px.
- One solid primary button for each view. Other buttons have a border only.
- Every control has a visible focus ring. Labels are above fields.
- A row that opens shows a caret.
- Transitions change colour or opacity only, in 100 to 200 ms.
- No third-party scripts, fonts or styles unless the project already uses them.
