function Para(el)
  if pandoc.utils.stringify(el) == "::REFS::" then
    return pandoc.Div({}, pandoc.Attr("refs"))
  end
end
