-- Colour [text]{.uncovered} red in PDF output. HTML gets the same colour from
-- assets/css/styles.css. Used on the schedule for topics that were planned but
-- not taught in Fall 2026.
function Span(el)
  if el.classes:includes("uncovered") and FORMAT:match("latex") then
    local out = { pandoc.RawInline("latex", "\\textcolor{uncovered}{") }
    for _, x in ipairs(el.content) do table.insert(out, x) end
    table.insert(out, pandoc.RawInline("latex", "}"))
    return out
  end
end
