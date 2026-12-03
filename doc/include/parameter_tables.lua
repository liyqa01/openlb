-- Typesets the parameter tables of the examples in the PDF.
--
-- parameter_tables.py generates them as pipe tables with the columns
-- Parameter, [Lattice,] Symbol, Value, Unit, Description and the same number
-- of dashes for every column, so LaTeX gave each column the same width. Long
-- parameter names such as LATTICE_RELAXATION_TIME then ran into the Symbol
-- column. For the PDF, this filter
--
--   * gives Parameter and Description more of the width than Value and Unit,
--   * sets the table in \small,
--   * allows line breaks in the parameter names and values, after "_", ".",
--     ",", ":", "(" and "[" and between digits, since even the wider columns
--     cannot hold names such as CONTACT_BOX_RESOLUTION_PER_DIRECTION or values
--     such as 0.000117647058823529 on one line.
--
-- The website keeps the tables as generated.

-- Relative column widths, summing to 1
local widths = {
  [5] = { 0.36, 0.10, 0.15, 0.13, 0.26 },        -- Parameter, Symbol, Value, Unit, Description
  [6] = { 0.30, 0.16, 0.08, 0.14, 0.11, 0.21 },  -- with Lattice after Parameter
}

local escapes = {
  ["\\"] = "\\textbackslash{}",
  ["{"] = "\\{",
  ["}"] = "\\}",
  ["_"] = "\\_",
  ["&"] = "\\&",
  ["%"] = "\\%",
  ["#"] = "\\#",
  ["$"] = "\\$",
  ["~"] = "\\textasciitilde{}",
  ["^"] = "\\textasciicircum{}",
}

local breakAfter = { ["_"] = true, ["."] = true, [","] = true, [":"] = true, ["("] = true, ["["] = true }

local function cellText(cell)
  return pandoc.utils.stringify(cell.contents)
end

local function isParameterTable(tbl)
  local rows = tbl.head.rows
  if #rows == 0 then
    return false
  end
  local cells = rows[1].cells
  return #cells >= 2 and cellText(cells[1]) == "Parameter"
    and (cellText(cells[2]) == "Symbol" or cellText(cells[2]) == "Lattice")
end

-- PHYS_CHAR_DENSITY -> PHYS\_\allowbreak{}CHAR\_\allowbreak{}DENSITY
-- Only ASCII characters are tested, so multibyte UTF-8 characters pass
-- through unchanged.
local function breakable(inline)
  if inline.t ~= "Str" then
    return nil
  end
  local text = inline.text
  local out = {}
  for i = 1, #text do
    local c = text:sub(i, i)
    local nextc = text:sub(i + 1, i + 1)
    out[#out + 1] = escapes[c] or c
    if i < #text and (breakAfter[c] or (c:match("%d") and nextc:match("%d"))) then
      out[#out + 1] = "\\allowbreak{}"
    end
  end
  return pandoc.RawInline("latex", table.concat(out))
end

function Table(tbl)
  if not FORMAT:match("latex") or not isParameterTable(tbl) then
    return nil
  end
  local ncols = #tbl.colspecs
  local w = widths[ncols]
  if w then
    for i, colspec in ipairs(tbl.colspecs) do
      tbl.colspecs[i] = { colspec[1], w[i] }
    end
  end
  -- Parameter is the first column, Value the third from the right
  local columns = { 1, ncols - 2 }
  for _, body in ipairs(tbl.bodies) do
    for _, row in ipairs(body.body) do
      for _, c in ipairs(columns) do
        local cell = row.cells[c]
        cell.contents = cell.contents:walk({ Str = breakable })
      end
    end
  end
  return {
    pandoc.RawBlock("latex", "\\begingroup\\small"),
    tbl,
    pandoc.RawBlock("latex", "\\endgroup"),
  }
end
