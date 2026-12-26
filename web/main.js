const $ = id => document.getElementById(id)
const make = (tag, text, cls) => {
  const el = document.createElement(tag)
  if (text !== undefined && text !== null) el.textContent = text
  if (cls) el.className = cls
  return el
}

let risksMeta = {}
let rosterSummaryMap = {}
let rosterStaffMap = {}
let currentDay = ''
let selectedFiles = []
let selectedCsvFile = null
let selectedYoloMode = 'hybrid'
let serverConfig = { ready: false, yolo_ready: false, yolo_mode: 'hybrid' }
let data = []
let urls = []
let cardRefs = []
let selectedRef = null
let userPinnedSelection = false
let detailBoost = false
let showBoxes = true
let zoomScale2x = false
let activeFilter = 'all'
let searchQuery = ''
let sortMode = 'priority'
let activeView = 'events'
let overviewTab = 'busy'
let batchResult = null
let mergedGroupMap = {}
let completedTickets = new Set()
let humanDecisions = {}
let currentBatchId = ''
let sampleTemplateUrl = ''
let stopRequested = false
let abortController = null
let activeBatchPrefix = ''
let activeBatchTotal = 0
let activeBatchFinishedLabel = ''

const DEMO_ROWS = [
  'EMP001,张伟,安全管理,一采区安全组,安全监察部,是',
  'EMP002,王芳,安全管理,二采区安全组,安全监察部,否',
  'EMP003,陈建国,安全管理,综采安全组,安全监察部,是',
  'EMP004,李强,机电维修,综采机电一队,机电运输部,是',
  'EMP005,刘洋,机电维修,综采机电二队,机电运输部,否',
  'EMP006,黄浩,机电维修,皮带运输检修班,机电运输部,是',
  'EMP007,陈杰,支护维护,支架维修一班,生产技术部,是',
  'EMP008,吴军,支护维护,支架维修二班,生产技术部,否',
  'EMP009,杨磊,一线人员,一班班组长,生产部,否',
  'EMP010,周敏,一线人员,二班班组长,生产部,否',
  'EMP011,赵刚,应急值班,全矿区应急组,调度指挥中心,是',
  'EMP012,孙涛,应急值班,矿井救援备勤组,调度指挥中心,是',
]

const MODE_LABELS = {
  hybrid: '边端级联',
  yolo_only: '本地离线',
  vlm_only: '在线分析',
}

function showToast(message, tone = 'info', durationMs = 2800) {
  const stack = $('toast_stack')
  if (!stack) return
  const el = make('div', message, `toast ${tone}`)
  stack.append(el)
  requestAnimationFrame(() => el.classList.add('show'))
  const timer = setTimeout(() => {
    el.classList.remove('show')
    setTimeout(() => el.remove(), 180)
  }, durationMs)
  el.onclick = () => {
    clearTimeout(timer)
    el.classList.remove('show')
    setTimeout(() => el.remove(), 150)
  }
}

function selected() {
  return Array.from(document.querySelectorAll('#options input:checked'), el => el.value)
}

function sampleCsv(dayOverride) {
  const day = dayOverride || $('day').value || '2026-12-20'
  const header = '\ufeff生效日期,员工编号,姓名,工作职责,所属部门,上级部门,是否今日值班\n'
  return new Blob([header + DEMO_ROWS.map(r => day + ',' + r).join('\n')], { type: 'text/csv;charset=utf-8' })
}

function getCurrentStaffList(day) {
  const key = day || currentDay || $('day').value
  return rosterStaffMap[key] || []
}

function setConfigCollapsed(collapsed) {
  $('config_panel').classList.toggle('collapsed', collapsed)
  $('config_collapsed_bar').style.display = collapsed ? 'flex' : 'none'
  $('config_body').style.display = collapsed ? 'none' : 'block'
  $('collapse_config').style.display = (!collapsed && data.length > 0) ? 'inline-block' : 'none'
}

function updateConfigSummary(fileCount, day, codeCount) {
  const srcLabel = MODE_LABELS[selectedYoloMode] || '在线分析'
  $('config_summary').textContent = `${srcLabel} · 共 ${fileCount} 张监控图 · 值班日期 ${day} · 已选 ${codeCount} 项风险`
}

function setActiveView(view) {
  activeView = view === 'overview' ? 'overview' : 'events'
  document.querySelectorAll('#view_switch .view-tab').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.view === activeView)
  })
  const showEvents = activeView === 'events'
  $('workspace').style.display = showEvents ? 'grid' : 'none'
  $('overview_panel').style.display = showEvents ? 'none' : 'block'
  if (!showEvents) renderOverviewPanel()
}

function renderRosterInfo(day) {
  const el = $('roster_info')
  const s = rosterSummaryMap[day]
  if (!s) {
    el.className = 'field-hint'
    el.textContent = '上传后自动识别日期与缺岗角色'
    return
  }
  let text = `在班 ${s.on_duty} 人 / 共 ${s.total} 人`
  if (s.absent_roles && s.absent_roles.length) {
    text += ` · 缺岗：${s.absent_roles.join('、')}`
    el.className = 'field-hint warn'
  } else {
    el.className = 'field-hint'
  }
  el.textContent = text
}

function syncCsvZoneLabel(file) {
  const btn = $('pick_csv')
  const cap = $('csv_drop_caption')
  if (file) {
    btn.textContent = file.name
    btn.classList.add('active')
    cap.textContent = '点击按钮或拖拽可更换 CSV'
    btn.closest('.field')?.classList.remove('is-missing')
  } else {
    btn.textContent = '选择值班表 CSV'
    btn.classList.remove('active')
    cap.textContent = '或将 .csv 文件拖拽至此处'
  }
}

async function previewRoster(file) {
  selectedCsvFile = file || null
  syncCsvZoneLabel(selectedCsvFile)
  rosterSummaryMap = {}
  rosterStaffMap = {}
  $('day_select').style.display = 'none'
  $('day_select').replaceChildren()
  if (!file) {
    renderRosterInfo('')
    return
  }
  const fd = new FormData()
  fd.append('csv', file)
  try {
    const res = await fetch('/roster/preview', { method: 'POST', headers: { 'X-Mine': '1' }, body: fd })
    if (!res.ok) {
      const msg = await res.text()
      $('roster_info').className = 'field-hint err'
      $('roster_info').textContent = '值班表格式错误：' + msg
      showToast('值班表格式错误：' + msg, 'err', 4000)
      return
    }
    const info = await res.json()
    rosterSummaryMap = info.summary || {}
    rosterStaffMap = info.staff || {}
    const dates = info.dates || []
    if (dates.length > 1) {
      for (const d of dates) {
        $('day_select').append(Object.assign(make('option', d), { value: d }))
      }
      $('day_select').value = info.default_day
      $('day_select').style.display = 'block'
    }
    if (info.default_day) $('day').value = info.default_day
    renderRosterInfo($('day').value)
    const sum = rosterSummaryMap[$('day').value]
    if (sum) showToast(`已载入值班表：在班 ${sum.on_duty}/${sum.total} 人`, 'ok', 2200)
  } catch (e) {
    $('roster_info').className = 'field-hint err'
    $('roster_info').textContent = '读取失败：' + String(e)
    showToast('读取值班表失败：' + String(e), 'err', 3500)
  }
}

function updateRiskTitle() {
  const total = Object.keys(risksMeta).length
  $('risk_title').textContent = `监控风险项（已选 ${selected().length} / ${total}）`
}

function setShortcutsOpen(open) {
  const pop = $('shortcuts_pop')
  const btn = $('toggle_shortcuts')
  if (!pop || !btn) return
  pop.hidden = !open
  btn.setAttribute('aria-expanded', String(open))
}

function bindDropZone(el, onFiles) {
  if (!el) return
  const stop = e => { e.preventDefault(); e.stopPropagation() }
  let depth = 0
  el.addEventListener('dragenter', e => { stop(e); depth++; el.classList.add('drag-over') })
  el.addEventListener('dragover', e => { stop(e); el.classList.add('drag-over') })
  el.addEventListener('dragleave', e => {
    stop(e)
    depth = Math.max(0, depth - 1)
    if (depth === 0) el.classList.remove('drag-over')
  })
  el.addEventListener('drop', e => {
    stop(e)
    depth = 0
    el.classList.remove('drag-over')
    const files = e.dataTransfer && e.dataTransfer.files
    if (files && files.length) onFiles(files)
  })
}

async function init() {
  const c = await (await fetch('/config')).json()
  serverConfig = c
  risksMeta = c.risks || {}

  if (c.yolo_ready && c.ready) selectedYoloMode = c.yolo_mode || 'hybrid'
  else if (c.yolo_ready && !c.ready) selectedYoloMode = 'yolo_only'
  else if (c.ready) selectedYoloMode = 'vlm_only'
  else selectedYoloMode = 'hybrid'

  const st = $('state_text')
  st.replaceChildren()
  const okDot = c.ready || c.yolo_ready
  st.append(make('span', '', `dot ${okDot ? 'ok' : 'warn'}`))
  let stateLabel = '未配置服务（请检查 .env 或本地模型）'
  if (c.ready && c.yolo_ready) stateLabel = '在线级联就绪（YOLO11s + 云端 VLM）'
  else if (c.yolo_ready && !c.ready) stateLabel = '纯本地离线就绪（YOLO11s，免 API）'
  else if (c.ready) stateLabel = '在线分析就绪（云端 VLM）'
  st.append(document.createTextNode(stateLabel))

  const isOfflineOnly = selectedYoloMode === 'yolo_only'
  $('run').textContent = isOfflineOnly ? '开始离线分析' : '开始分析'

  $('day').value = c.day
  const refreshTemplate = () => {
    if (sampleTemplateUrl) URL.revokeObjectURL(sampleTemplateUrl)
    sampleTemplateUrl = URL.createObjectURL(sampleCsv())
    $('sample').href = sampleTemplateUrl
  }
  $('day').onchange = () => {
    refreshTemplate()
    renderRosterInfo($('day').value)
  }
  $('day_select').onchange = () => {
    $('day').value = $('day_select').value
    refreshTemplate()
    renderRosterInfo($('day').value)
  }
  refreshTemplate()

  $('pick_csv').onclick = () => $('sheet').click()
  $('sheet').onchange = () => {
    const file = $('sheet').files && $('sheet').files[0]
    if (file) previewRoster(file)
  }
  bindDropZone($('csv_dropzone'), files => {
    const csv = Array.from(files).find(f => /\.csv$/i.test(f.name))
    if (!csv) return showToast('请拖入 .csv 格式的值班表文件', 'warn')
    previewRoster(csv)
  })

  const handleImagePick = (fileList, isFolder, fromDrop = false) => {
    const allFiles = Array.from(fileList || [])
    const imgRe = /\.(jpe?g|png|webp|bmp)$/i
    const imgs = allFiles.filter(f => imgRe.test(f.name))
    const nonImgs = allFiles.filter(f => !imgRe.test(f.name))
    selectedFiles = imgs

    $('img_dropzone').closest('.field')?.classList.remove('is-missing')
    $('clear_images').hidden = !imgs.length
    $('pick_files').classList.toggle('active', !isFolder && imgs.length > 0)
    $('pick_folder').classList.toggle('active', isFolder && imgs.length > 0)

    const infoEl = $('folder_info')
    if (!allFiles.length) {
      infoEl.className = 'field-hint'
      infoEl.textContent = '支持单选/多选 jpg、png、webp、bmp 或整目录'
      $('pick_files').classList.remove('active')
      $('pick_folder').classList.remove('active')
      return
    }

    const exts = Array.from(new Set(nonImgs.map(f => {
      const m = f.name.match(/\.[^.]+$/)
      return m ? m[0].toLowerCase() : '无后缀'
    }))).slice(0, 3)
    const extNote = exts.length ? `（如 ${exts.join('、')}）` : ''

    if (!imgs.length && nonImgs.length) {
      infoEl.className = 'field-hint err'
      infoEl.textContent = `所选 ${nonImgs.length} 个文件均非支持的图片格式，请重新选择`
      if (fromDrop) showToast('未检测到有效图片文件', 'warn')
    } else if (imgs.length && nonImgs.length) {
      infoEl.className = 'field-hint warn'
      infoEl.textContent = `已选 ${imgs.length} 张图片；已自动忽略 ${nonImgs.length} 个非图片文件${extNote}`
      if (fromDrop) showToast(`已导入 ${imgs.length} 张图片（忽略 ${nonImgs.length} 个非图片）`, 'warn')
    } else if (imgs.length === 1) {
      infoEl.className = 'field-hint'
      infoEl.textContent = `已选 1 张图片：${imgs[0].name}`
      if (fromDrop) showToast(`已导入图片：${imgs[0].name}`, 'ok', 2000)
    } else {
      infoEl.className = 'field-hint'
      infoEl.textContent = `已选 ${imgs.length} 张图片（${isFolder ? '文件夹模式' : '多文件模式'}）`
      if (fromDrop) showToast(`已导入 ${imgs.length} 张图片`, 'ok', 2000)
    }
  }

  $('pick_files').onclick = () => $('files_input').click()
  $('pick_folder').onclick = () => $('folder').click()
  $('clear_images').onclick = () => {
    $('files_input').value = ''
    $('folder').value = ''
    handleImagePick([], false)
  }
  $('files_input').onchange = () => {
    $('folder').value = ''
    handleImagePick($('files_input').files, false)
  }
  $('folder').onchange = () => {
    $('files_input').value = ''
    handleImagePick($('folder').files, true)
  }
  bindDropZone($('img_dropzone'), files => handleImagePick(files, false, true))

  for (const [code, info] of Object.entries(risksMeta)) {
    const name = info.name || info[0]
    const level = info.level || info[1]
    const isHigh = String(level).includes('高')
    const item = make('label', '', 'risk-item')
    item.append(
      Object.assign(make('input', ''), { type: 'checkbox', checked: true, value: code }),
      make('span', code, 'risk-code'),
      make('span', name, 'risk-name'),
      make('span', isHigh ? '高风险' : '中风险', `level-tag ${isHigh ? 'high' : 'mid'}`),
    )
    $('options').append(item)
  }
  $('options').onchange = updateRiskTitle
  updateRiskTitle()

  document.querySelectorAll('.preset-group button').forEach(btn => {
    btn.onclick = () => {
      const preset = btn.dataset.preset
      document.querySelectorAll('#options input[type="checkbox"]').forEach(cb => {
        const cat = (risksMeta[cb.value] && risksMeta[cb.value].category) || ''
        if (preset === 'all') cb.checked = true
        else if (preset === 'none') cb.checked = false
        else cb.checked = (cat === preset)
      })
      updateRiskTitle()
    }
  })

  document.querySelectorAll('#view_switch .view-tab').forEach(btn => {
    btn.onclick = () => setActiveView(btn.dataset.view)
  })

  document.querySelectorAll('#overview_tabs .ov-tab-btn').forEach(btn => {
    btn.onclick = () => {
      overviewTab = btn.dataset.otab
      document.querySelectorAll('#overview_tabs .ov-tab-btn').forEach(b => b.classList.toggle('active', b === btn))
      renderOverviewPanel()
    }
  })

  document.querySelectorAll('#filter_tabs .filter-btn').forEach(btn => {
    btn.onclick = () => {
      activeFilter = btn.dataset.filter
      document.querySelectorAll('#filter_tabs .filter-btn').forEach(b => b.classList.toggle('active', b === btn))
      applyFiltersAndSort()
      const vis = getOrderedRefs(true)
      if (vis.length && (!selectedRef || selectedRef.el.classList.contains('hidden'))) {
        selectRef(vis[0], true)
      } else {
        renderDetailPane()
      }
    }
  })

  $('queue_search').oninput = () => {
    searchQuery = $('queue_search').value.trim().toLowerCase()
    $('queue_search_clear').hidden = !searchQuery
    applyFiltersAndSort()
    const vis = getOrderedRefs(true)
    if (vis.length && (!selectedRef || selectedRef.el.classList.contains('hidden'))) {
      selectRef(vis[0], false)
    } else if (!vis.length) {
      renderDetailPane()
    }
  }
  $('queue_search_clear').onclick = () => {
    $('queue_search').value = ''
    searchQuery = ''
    $('queue_search_clear').hidden = true
    applyFiltersAndSort()
    renderDetailPane()
    $('queue_search').focus()
  }

  $('sort_mode').onchange = () => {
    sortMode = $('sort_mode').value
    applyFiltersAndSort()
    renderDetailPane()
  }

  const triggerStop = () => {
    stopRequested = true
    if (abortController) abortController.abort()
    $('stop').disabled = true
    $('stop_collapsed').disabled = true
    showToast('正在停止扫描…', 'warn', 2000)
  }

  $('run').onclick = () => start()
  $('stop').onclick = triggerStop
  $('stop_collapsed').onclick = triggerStop
  $('expand_config').onclick = () => setConfigCollapsed(false)
  $('collapse_config').onclick = () => setConfigCollapsed(true)

  $('toggle_shortcuts').onclick = e => {
    e.stopPropagation()
    setShortcutsOpen($('shortcuts_pop').hidden)
  }
  document.addEventListener('click', e => {
    if (!$('shortcuts_pop').hidden && !e.target.closest('.shortcuts-wrap')) {
      setShortcutsOpen(false)
    }
  })

  $('close_zoom').onclick = closeZoomModal
  $('zoom_modal').onclick = e => { if (e.target === $('zoom_modal')) closeZoomModal() }
  $('zoom_boost').onclick = toggleBoost
  $('zoom_boxes').onclick = toggleBoxes
  $('zoom_scale').onclick = toggleZoomScale
  $('zoom_prev').onclick = () => navigateSelection(-1)
  $('zoom_next').onclick = () => navigateSelection(1)

  document.addEventListener('keydown', e => {
    const zoomOpen = $('zoom_modal').classList.contains('open')
    const histOpen = $('history_modal').classList.contains('open')

    if (e.key === 'Escape') {
      if (zoomOpen) closeZoomModal()
      else if (histOpen) $('history_modal').classList.remove('open')
      else if (!$('shortcuts_pop').hidden) setShortcutsOpen(false)
      return
    }
    const tag = (document.activeElement && document.activeElement.tagName) || ''
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return
    if (histOpen) return

    if (e.key === '1' && data.length) { setActiveView('events'); return }
    if (e.key === '2' && data.length) { setActiveView('overview'); return }

    if (activeView !== 'events' || !data.length || $('workspace').style.display === 'none') return

    const low = e.key.toLowerCase()
    if (low === 'b') { toggleBoost(); return }
    if (low === 'h') { toggleBoxes(); return }
    if (low === 'z') {
      if (zoomOpen) closeZoomModal()
      else if (selectedRef) openZoomModal(selectedRef)
      return
    }
    if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
      e.preventDefault()
      navigateSelection(-1)
    } else if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
      e.preventDefault()
      navigateSelection(1)
    }
  })

  $('open_history').onclick = openHistory
  $('close_history').onclick = () => $('history_modal').classList.remove('open')
  $('history_modal').onclick = e => { if (e.target === $('history_modal')) $('history_modal').classList.remove('open') }
}

function toggleBoost() {
  detailBoost = !detailBoost
  document.querySelectorAll('.compare-canvas, .compare-img').forEach(el => {
    el.classList.toggle('boost', detailBoost)
  })
  const dBtn = $('detail_boost_btn')
  if (dBtn) dBtn.classList.toggle('btn-active', detailBoost)
  $('zoom_boost').classList.toggle('btn-active', detailBoost)
}

function toggleBoxes() {
  showBoxes = !showBoxes
  const dBtn = $('detail_boxes_btn')
  if (dBtn) {
    dBtn.textContent = showBoxes ? '隐藏框' : '显示框'
    dBtn.classList.toggle('btn-active', !showBoxes)
  }
  const zBtn = $('zoom_boxes')
  zBtn.textContent = showBoxes ? '隐藏框' : '显示框'
  zBtn.classList.toggle('btn-active', !showBoxes)

  if (selectedRef) {
    const r = selectedRef.record
    const aiBoxes = showBoxes ? collectAiBoxes(r) : []
    const hasAiHit = !!(r.agent1 && Array.isArray(r.agent1.risks) && r.agent1.risks.length) || !!(r.agent2 && r.agent2.length)
    const emptyText = showBoxes ? (hasAiHit ? '无坐标框，请结合文字依据核验' : '未标记风险区域') : ''
    const dc = $('detail_ai_canvas')
    if (dc) drawAnnotatedCanvas(dc, selectedRef.thumbUrl, aiBoxes, emptyText)
    const zc = $('zoom_ai_canvas')
    if (zc) drawAnnotatedCanvas(zc, selectedRef.thumbUrl, aiBoxes, emptyText)
  }
}

function toggleZoomScale() {
  zoomScale2x = !zoomScale2x
  document.querySelectorAll('.zoom-media-frame').forEach(el => {
    el.classList.toggle('zoomed', zoomScale2x)
  })
  $('zoom_scale').textContent = zoomScale2x ? '适应窗口' : '1× 放大'
  $('zoom_scale').classList.toggle('btn-active', zoomScale2x)
}

function getEngineBadge(r) {
  if (r.human_arbitration) return { text: '人工', cls: 'human', detail: '已人工仲裁' }
  const st = r.agent1_stats || {}
  const y = r.yolo || {}
  if (r.yolo_mode === 'yolo_only' || st.vlm_skipped) {
    const ms = y.latency_ms ? ` · ${Math.round(y.latency_ms)}ms` : ''
    return { text: 'YOLO', cls: 'yolo', detail: `本地 YOLO11s 快路径${ms}` }
  }
  if (st.cascade_path === 'yolo_grey_zone' || st.cascade_path === 'yolo_zero_detections') {
    const why = st.cascade_path === 'yolo_grey_zone' ? '灰区' : '零检出'
    return { text: '升云', cls: 'vlm', detail: `YOLO ${why} → 云端 VLM 复核` }
  }
  return { text: 'VLM', cls: 'vlm', detail: '云端视觉大模型' }
}

function classifyRecord(r) {
  const orders = r.agent2 || []
  const arb = r.human_arbitration || null
  const isRejected = arb && (arb.action === 'reject' || (arb.action === 'override' && !arb.risk))

  let isHit = orders.length > 0
  let isHigh = orders.some(a => a.risk && String(a.risk.level).includes('高'))
  let isFallback = orders.some(a => a.is_emergency_fallback || a.is_queued || (a.notify_departments && a.notify_departments.length))
  const hasLowConf = !!(r.agent1 && Array.isArray(r.agent1.risks) && r.agent1.risks.some(x => x && x.confidence === 'low'))
  const isUncertainOrigin = !!(r.error || !r.agent1 || (r.agent1 && r.agent1.uncertain) || hasLowConf)
  const needsArb = isUncertainOrigin
  const isPendingArb = !arb && needsArb
  const canArbitrate = needsArb || !!arb
  let isUncertain = !(arb && arb.action === 'override') && isUncertainOrigin
  let isClean = !isUncertain && !isHit

  if (isRejected) {
    isHit = false
    isHigh = false
    isFallback = false
    isUncertain = false
    isClean = true
  }

  let priority = 0
  if (isRejected) priority = 0
  else if (isHigh && orders.some(a => a.is_queued)) priority = 600
  else if (isHigh && orders.some(a => a.is_emergency_fallback)) priority = 500
  else if (isHigh) priority = 400
  else if (isPendingArb) priority = 350
  else if (isFallback) priority = 300
  else if (isHit) priority = 200
  else if (isUncertain) priority = 100
  else priority = 0

  return { isHit, isHigh, isFallback, isClean, isPendingArb, canArbitrate, isRejected, priority }
}

function getOrderedRefs(visibleOnly = true) {
  const ordered = [...cardRefs]
  if (sortMode === 'priority') {
    ordered.sort((a, b) => (b.flags.priority - a.flags.priority) || (a.index - b.index))
  } else {
    ordered.sort((a, b) => a.index - b.index)
  }
  return visibleOnly ? ordered.filter(ref => !ref.el.classList.contains('hidden')) : ordered
}

function matchesSearch(ref, q) {
  if (!q) return true
  const r = ref.record
  const parts = [r.file || '']
  for (const o of (r.agent2 || [])) {
    if (o.risk) parts.push(o.risk.code || '', o.risk.name || '')
    if (o.person) parts.push(o.person.name || '', o.person.id || '', o.person.job || '')
    if (o.role) parts.push(o.role)
  }
  if (r.agent1 && Array.isArray(r.agent1.risks)) {
    for (const x of r.agent1.risks) {
      parts.push(x.code || '', x.name || '', x.evidence || '')
    }
  }
  if (ref.flags.isPendingArb) parts.push('存疑 待仲裁')
  if (ref.flags.isClean) parts.push('正常 无隐患')
  return parts.join(' ').toLowerCase().includes(q)
}

function applyFiltersAndSort() {
  const counts = { all: 0, pending_arb: 0, hit: 0, fallback: 0, clean: 0 }
  const ordered = getOrderedRefs(false)
  const container = $('results')
  const emptyOld = container.querySelector('.queue-empty')
  if (emptyOld) emptyOld.remove()

  let visibleCount = 0
  for (const ref of ordered) {
    const f = ref.flags
    counts.all++
    if (f.isPendingArb) counts.pending_arb++
    if (f.isHit) counts.hit++
    if (f.isFallback) counts.fallback++
    if (f.isClean) counts.clean++

    const matchTab =
      activeFilter === 'all' ||
      (activeFilter === 'pending_arb' && f.isPendingArb) ||
      (activeFilter === 'hit' && f.isHit) ||
      (activeFilter === 'fallback' && f.isFallback) ||
      (activeFilter === 'clean' && f.isClean)
    const visible = matchTab && matchesSearch(ref, searchQuery)
    ref.el.classList.toggle('hidden', !visible)
    if (visible) visibleCount++
    container.append(ref.el)
  }

  if (counts.all > 0 && visibleCount === 0) {
    container.append(make('div', searchQuery ? '无匹配的监控记录' : '当前筛选条件下没有记录', 'queue-empty'))
  }

  $('queue_title').textContent = `事件清单（${visibleCount} / ${counts.all}）`
  $('tab_events').textContent = `监控事件与复核（${counts.all}）`

  const labels = {
    all: '全部',
    pending_arb: '待仲裁',
    hit: '有隐患',
    fallback: '应急/排队',
    clean: '正常',
  }
  document.querySelectorAll('#filter_tabs .filter-btn').forEach(btn => {
    const k = btn.dataset.filter
    btn.textContent = `${labels[k]}（${counts[k]}）`
  })
}

function rebuildMergedGroupMap() {
  mergedGroupMap = {}
  const incs = (batchResult && batchResult.incidents) || []
  let seq = 0
  for (const inc of incs) {
    const files = inc.source_files || []
    if (files.length > 1) {
      seq++
      const key = inc.incident_key || inc.code
      mergedGroupMap[key] = {
        id: seq,
        count: files.length,
        name: `合并组 #${seq}`,
        fullLabel: `合并组 #${seq}（共 ${files.length} 张）`,
        shortBadge: `组#${seq}`,
        files: [...files],
      }
    }
  }
}

function updateBusStrip() {
  const strip = $('bus_strip')
  const list = $('bus_log_list')
  list.replaceChildren()
  const logs = (batchResult && batchResult.bus_logs) || []
  if (!logs.length) {
    strip.style.display = 'none'
    return
  }
  strip.style.display = 'block'
  const nGroups = Object.keys(mergedGroupMap).length
  const nMerge = logs.filter(l => l.type === 'merge_upgrade').length
  const nPrio = logs.filter(l => l.type === 'priority_preempt').length
  const parts = []
  if (nGroups) parts.push(`合并组 ${nGroups} 组`)
  if (nMerge) parts.push(`升级 ${nMerge}`)
  if (nPrio) parts.push(`抢占 ${nPrio}`)
  $('bus_summary').textContent = `总线记录：${parts.join(' · ')}（展开）`
  for (const l of logs) {
    list.append(make('li', l.message))
  }
}

function renderKpiChips({ incCount, todoCount, doneCount, queuedCount, pendingArbCount, deptList, jsonRate, vlmSkipped }) {
  const wrap = $('kpi_chips')
  wrap.replaceChildren()

  const addChip = (text, cls, onClick) => {
    const chip = make(onClick ? 'button' : 'span', text, `kpi-chip ${cls}${onClick ? '' : ' static'}`)
    if (onClick) {
      chip.type = 'button'
      chip.onclick = onClick
    }
    wrap.append(chip)
  }

  if (batchResult) {
    addChip(`事件 ${incCount}`, 'info', () => {
      setActiveView('events')
      activeFilter = 'hit'
      document.querySelectorAll('#filter_tabs .filter-btn').forEach(b => b.classList.toggle('active', b.dataset.filter === 'hit'))
      applyFiltersAndSort()
      const vis = getOrderedRefs(true)
      if (vis.length) selectRef(vis[0], true)
    })
    addChip(`派单 ${todoCount - doneCount}/${todoCount}`, 'ok', () => setActiveView('overview'))
  }
  if (queuedCount > 0) {
    addChip(`排队 ${queuedCount}`, 'warn', () => {
      overviewTab = 'busy'
      document.querySelectorAll('#overview_tabs .ov-tab-btn').forEach(b => b.classList.toggle('active', b.dataset.otab === 'busy'))
      setActiveView('overview')
    })
  }
  if (pendingArbCount > 0) {
    addChip(`待仲裁 ${pendingArbCount}`, 'warn', () => {
      setActiveView('events')
      activeFilter = 'pending_arb'
      document.querySelectorAll('#filter_tabs .filter-btn').forEach(b => b.classList.toggle('active', b.dataset.filter === 'pending_arb'))
      applyFiltersAndSort()
      const vis = getOrderedRefs(true)
      if (vis.length) selectRef(vis[0], true)
    })
  }
  if (deptList.length) {
    addChip(`通知部门：${deptList.join('、')}`, 'err', () => {
      overviewTab = 'off_duty'
      document.querySelectorAll('#overview_tabs .ov-tab-btn').forEach(b => b.classList.toggle('active', b.dataset.otab === 'off_duty'))
      setActiveView('overview')
    })
  }
  if (vlmSkipped > 0) {
    addChip(`本地快路径 ${vlmSkipped}/${data.length}`, 'ok')
  }
  if (jsonRate !== null) {
    addChip(`JSON 解析 ${jsonRate.toFixed(1)}%`, '')
  }
}

function updateStatusSummary(prefix, total, finishedLabel) {
  const allAssignments = batchResult
    ? batchResult.incidents.flatMap(inc => inc.role_assignments || [])
    : []
  const todoCount = allAssignments.filter(a => a.ticket).length
  const doneCount = allAssignments.filter(a => a.ticket && completedTickets.has(a.ticket)).length
  const activeTodos = todoCount - doneCount
  const queuedCount = allAssignments.filter(a => a.is_queued && !(a.ticket && completedTickets.has(a.ticket))).length
  const deptList = batchResult ? (batchResult.dept_notifications || []).map(d => d.department) : []
  const pendingArbCount = cardRefs.filter(ref => ref.flags.isPendingArb).length
  const incCount = batchResult ? batchResult.incidents.length : 0

  $('tab_overview').textContent = `派单总览 · 人员 Todo（${activeTodos} 单待办）`
  $('status_text').textContent = `${prefix}${finishedLabel}：${data.length} / ${total} 张`

  let validCalls = 0, totalCalls = 0, vlmSkipped = 0
  for (const r of data) {
    if (r.demo || r.vision_skipped || r.error) continue
    const st = r.agent1_stats
    if (st && st.vlm_skipped) {
      vlmSkipped++
      continue
    }
    if (!r.cache_hit) {
      if (st && st.total_calls > 0) {
        validCalls += st.valid_calls
        totalCalls += st.total_calls
      } else if (r.attempts && r.attempts.length) {
        totalCalls += r.attempts.length
        if (r.agent1) validCalls += 1
      }
    }
  }
  if (batchResult && batchResult.agent2_stats) {
    validCalls += batchResult.agent2_stats.valid_calls || 0
    totalCalls += batchResult.agent2_stats.total_calls || 0
  }
  const jsonRate = totalCalls > 0 ? (validCalls / totalCalls) * 100 : null

  renderKpiChips({ incCount, todoCount, doneCount, queuedCount, pendingArbCount, deptList, jsonRate, vlmSkipped })
}

function getQueueBadgeAndSummary(r, flags) {
  const primary = (r.agent2 && r.agent2[0]) || null
  const tentative = (r.agent1 && Array.isArray(r.agent1.risks) && r.agent1.risks[0]) || null
  const displayRisk = (primary && primary.risk) || tentative
  const shortRiskName = displayRisk
    ? String(displayRisk.name || (risksMeta[displayRisk.code] && risksMeta[displayRisk.code].name) || '').replace(/（.*?）|\(.*?\)/g, '').trim()
    : ''

  if (flags.isRejected) {
    return { tagText: '无隐患', tagCls: 'ok', title: '正常无隐患', meta: '人工判定没问题' }
  }
  if (flags.isPendingArb) {
    return {
      tagText: '存疑',
      tagCls: 'mid',
      title: displayRisk ? `疑似 ${displayRisk.code} ${shortRiskName}` : (r.error ? '分析失败' : '需人工判定'),
      meta: '待人工判定',
    }
  }
  if (flags.isHigh && primary) {
    const hasQ = (r.agent2 || []).some(a => a.is_queued)
    return {
      tagText: hasQ ? '高风险·排队' : '高风险',
      tagCls: 'high',
      title: `${primary.risk.code} ${shortRiskName}`,
      meta: `${(r.agent2 || []).length} 职责协同`,
    }
  }
  if (flags.isHit && primary) {
    const hasEm = (r.agent2 || []).some(a => a.is_emergency_fallback)
    const hasQ = (r.agent2 || []).some(a => a.is_queued)
    return {
      tagText: hasQ ? '排队' : (hasEm ? '应急' : '中风险'),
      tagCls: 'mid',
      title: `${primary.risk.code} ${shortRiskName}`,
      meta: `${(r.agent2 || []).length} 职责协同`,
    }
  }
  if (r.error || !r.agent1) {
    return { tagText: '失败', tagCls: 'high', title: '分析失败', meta: '待人工判定' }
  }
  return { tagText: '正常', tagCls: 'ok', title: '未检出隐患', meta: '无需派单' }
}

function updateQueueItem(ref) {
  const r = ref.record
  const flags = ref.flags
  const el = ref.el
  el.classList.remove('is-high', 'is-pending-arb', 'is-emergency')
  if (flags.isHigh) el.classList.add('is-high')
  else if (flags.isPendingArb) el.classList.add('is-pending-arb')
  else if (flags.isFallback) el.classList.add('is-emergency')
  el.classList.toggle('active', ref === selectedRef)

  const grp = (r.bus_incident && mergedGroupMap[r.bus_incident.incident_key || r.bus_incident.code]) || null
  if (ref.thumbBadge) {
    ref.thumbBadge.hidden = !grp
    ref.thumbBadge.textContent = grp ? grp.shortBadge : ''
    ref.thumbBadge.title = grp ? grp.fullLabel : ''
  }

  const info = getQueueBadgeAndSummary(r, flags)
  const eng = getEngineBadge(r)
  const top = make('div', '', 'queue-top')
  top.append(make('span', info.tagText, `level-tag ${info.tagCls}`), make('span', info.title, 'queue-title'))
  const metaRow = make('div', '', 'queue-meta-row')
  metaRow.append(make('span', eng.text, `engine-pill ${eng.cls}`), make('span', `${info.meta} · ${r.file}`, 'queue-meta mono'))

  ref.infoEl.replaceChildren(top, metaRow)
}

function renderQueueItem(r, file, scanIndex) {
  const url = URL.createObjectURL(file)
  urls.push(url)

  const item = make('div', '', 'queue-item')
  item.setAttribute('role', 'button')
  item.tabIndex = 0
  const thumbWrap = make('div', '', 'queue-thumb-wrap')
  const thumb = Object.assign(make('img', '', 'queue-thumb'), { src: url, alt: r.file })
  const thumbBadge = make('span', '', 'thumb-badge')
  thumbBadge.hidden = true
  thumbWrap.append(thumb, thumbBadge)
  const infoEl = make('div', '', 'queue-info')
  item.append(thumbWrap, infoEl)

  const ref = { el: item, infoEl, thumbBadge, record: r, flags: classifyRecord(r), index: scanIndex, thumbUrl: url }
  item.onclick = () => {
    userPinnedSelection = true
    selectRef(ref, false)
  }
  item.onkeydown = e => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      userPinnedSelection = true
      selectRef(ref, false)
    }
  }
  updateQueueItem(ref)
  $('results').append(item)
  cardRefs.push(ref)
  return ref
}

function getSelectionNavState() {
  if (!selectedRef) return { prevRef: null, nextRef: null, posText: '', removedFromFilter: false }
  const visibleList = getOrderedRefs(true)
  const idx = visibleList.indexOf(selectedRef)
  if (idx !== -1) {
    return {
      prevRef: visibleList[idx - 1] || null,
      nextRef: visibleList[idx + 1] || null,
      posText: `第 ${idx + 1} / ${visibleList.length} 张`,
      removedFromFilter: false,
    }
  }
  return {
    prevRef: null,
    nextRef: visibleList[0] || null,
    posText: `已移出当前筛选（余 ${visibleList.length} 张）`,
    removedFromFilter: true,
  }
}

function selectRef(ref, scrollList = false) {
  selectedRef = ref
  for (const other of cardRefs) {
    other.el.classList.toggle('active', other === selectedRef)
  }
  if (scrollList && ref && !ref.el.classList.contains('hidden')) {
    ref.el.scrollIntoView({ block: 'nearest' })
  }
  renderDetailPane()
  if ($('zoom_modal').classList.contains('open') && ref) {
    populateZoomModal(ref)
  }
}

function navigateSelection(delta) {
  const visibleList = getOrderedRefs(true)
  if (!visibleList.length) return
  if (!selectedRef) {
    userPinnedSelection = true
    selectRef(visibleList[0], true)
    return
  }
  const nav = getSelectionNavState()
  const target = delta < 0 ? nav.prevRef : nav.nextRef
  if (!target) return
  userPinnedSelection = true
  selectRef(target, true)
}

function findNextPendingArb(excludeRef) {
  return getOrderedRefs(false).find(ref => ref !== excludeRef && ref.flags.isPendingArb) || null
}

function renderRiskSpecBox(boxEl, code) {
  boxEl.replaceChildren()
  if (!code) {
    boxEl.append(make('div', '判定为无隐患，不生成派单。'))
    return
  }
  const info = risksMeta[code]
  if (!info) return
  const addRow = (k, v) => {
    if (!v) return
    const row = make('div', '', 'risk-spec-row')
    row.append(make('span', k, 'risk-spec-key'), document.createTextNode(v))
    boxEl.append(row)
  }
  addRow('正例特征：', info.positive || '')
  addRow('排除情况：', info.exclude || '')
  if (info.roles && info.roles.length) addRow('所需职责：', info.roles.join(' / '))
}

function buildOutcomeNodes(r, container) {
  const arb = r.human_arbitration || null
  const isOverridden = !!(arb && arb.action === 'override')
  const isCleared = !!(arb && !arb.risk)
  const inc = r.bus_incident || null

  if (isCleared) {
    const head = make('div', '', 'res-head')
    head.append(make('span', '正常无隐患', 'level-tag ok'))
    container.append(head, make('div', '人工判定没问题，无需派单。', 'plain-msg'))
    return
  }

  if (r.agent1 && r.agent1.uncertain && !isOverridden) {
    const head = make('div', '', 'res-head')
    head.append(make('span', '存疑 · 待人工判定', 'level-tag mid'))
    container.append(head, make('div', r.agent1.summary || '画面存在遮挡或光照异常，请人工判定。', 'plain-msg'))
    if (Array.isArray(r.agent1.risks) && r.agent1.risks.length) {
      for (const item of r.agent1.risks) {
        const meta = risksMeta[item.code] || {}
        const rName = item.name || meta.name || ''
        container.append(make('div', `疑似：${item.code} ${rName}${item.evidence ? ' — ' + item.evidence : ''}（待人工判定后派单）`, 'notify-line'))
      }
    }
    return
  }

  if ((r.error || !r.agent1) && !isOverridden) {
    const head = make('div', '', 'res-head')
    head.append(make('span', '分析失败', 'level-tag high'))
    container.append(head, make('div', r.error || '模型调用或解析失败，请人工判定。', 'err-msg'))
    return
  }

  const orders = r.agent2 || []
  if (!orders.length) {
    const head = make('div', '', 'res-head')
    head.append(make('span', '正常无隐患', 'level-tag ok'))
    container.append(head, make('div', '未检出风险项，无需派单。', 'plain-msg'))
    return
  }

  const title = make('div', '', 'order-title')
  const level = inc ? inc.level : orders[0].level
  const isHigh = String(level || '').includes('高')
  title.append(
    make('span', isHigh ? '高风险' : '中风险', `level-tag ${isHigh ? 'high' : 'mid'}`),
    make('span', inc ? `${inc.code} ${inc.name}` : `${orders[0].code} ${orders[0].name}`),
  )
  container.append(title)

  if (inc && inc.evidence) {
    container.append(make('p', `依据：${inc.evidence}`, 'order-ev'))
  }

  if (inc && (inc.action_plan || inc.agent2_reason)) {
    const planBox = make('div', '', 'action-plan-box')
    if (inc.action_plan) {
      planBox.append(
        make('div', '现场处置建议（Agent 2）', 'action-plan-title'),
        make('div', inc.action_plan, 'action-plan-text'),
      )
    }
    if (inc.agent2_reason) {
      planBox.append(make('div', `Agent 2 调度依据：${inc.agent2_reason}`, 'agent2-reason'))
    }
    container.append(planBox)
  }

  const roleList = make('div', '', 'role-dispatch-list')
  for (const a of orders) {
    const row = make('div', '', 'role-row')
    const top = make('div', '', 'role-row-top')
    top.append(make('span', `职责：${a.role}`, 'level-tag info'))

    if (a.person) {
      top.append(make('span', `${a.person.name}（${a.person.id} · ${a.person.job}）`))
      top.append(make('span', a.duty_status ? '今日值班：是' : '今日值班：否', `level-tag ${a.duty_status ? 'ok' : 'high'}`))
    } else {
      top.append(make('span', '待人工处理', 'level-tag high'))
    }

    const dCls = a.is_queued ? 'mid' : (a.is_emergency_fallback ? 'mid' : 'ok')
    top.append(make('span', a.dispatch_type, `level-tag ${dCls}`))

    if (a.ticket) {
      const done = completedTickets.has(a.ticket)
      const qLabel = done ? '已完成' : (a.queue_pos > 1 ? `排队 #${a.queue_pos}` : '执行中 #1')
      const qCls = done ? 'ok' : (a.queue_pos > 1 ? 'mid' : 'info')
      top.append(make('span', qLabel, `level-tag ${qCls}`))
      top.append(make('span', a.ticket, 'mono'))
    }
    row.append(top)

    if (a.notify_departments && a.notify_departments.length) {
      row.append(make('div', `已通知上级部门：${a.notify_departments.join('、')}`, 'notify-line'))
    }
    row.append(make('div', a.reason || '', 'role-row-sub'))
    roleList.append(row)
  }
  container.append(roleList)
}

function collectAiBoxes(r) {
  const entries = []
  const rawRisks = (r.agent1 && Array.isArray(r.agent1.risks) && r.agent1.risks.length)
    ? r.agent1.risks
    : []
  for (const item of rawRisks) {
    if (!item || !item.code) continue
    const meta = risksMeta[item.code] || {}
    const name = item.name || meta.name || ''
    const level = item.level || meta.level || ''
    const boxes = Array.isArray(item.bboxes) ? item.bboxes : []
    for (const box of boxes) {
      if (Array.isArray(box) && box.length === 4 && box.every(v => typeof v === 'number' && !Number.isNaN(v))) {
        entries.push({ code: item.code, name, level, box })
      }
    }
  }
  return entries
}

function drawAnnotatedCanvas(canvas, imgUrl, boxEntries, emptyLabel = '') {
  const renderToken = String(Date.now()) + ':' + Math.random()
  canvas.dataset.renderToken = renderToken
  const img = new Image()
  img.onload = () => {
    if (canvas.dataset.renderToken !== renderToken) return
    const nw = img.naturalWidth || 856
    const nh = img.naturalHeight || 480
    const scale = nw > 1400 ? 1400 / nw : 1
    const cw = Math.round(nw * scale)
    const ch = Math.round(nh * scale)
    canvas.width = cw
    canvas.height = ch
    const ctx = canvas.getContext('2d')
    ctx.drawImage(img, 0, 0, cw, ch)

    const strokeW = Math.max(2.5, Math.round(cw / 260))
    const fontSize = Math.max(13, Math.round(cw / 42))
    ctx.font = `600 ${fontSize}px "PingFang SC", "Microsoft YaHei UI", "Segoe UI", sans-serif`
    ctx.textBaseline = 'top'

    if (boxEntries.length) {
      for (const entry of boxEntries) {
        const [bx1, by1, bx2, by2] = entry.box
        const x = Math.round((bx1 / 1000) * cw)
        const y = Math.round((by1 / 1000) * ch)
        const w = Math.max(4, Math.round(((bx2 - bx1) / 1000) * cw))
        const h = Math.max(4, Math.round(((by2 - by1) / 1000) * ch))
        const isHigh = String(entry.level || '').includes('高')
        const strokeColor = isHigh ? '#ef4444' : '#f59e0b'
        const fillColor = isHigh ? 'rgba(239, 68, 68, 0.14)' : 'rgba(245, 158, 11, 0.14)'

        ctx.fillStyle = fillColor
        ctx.fillRect(x, y, w, h)
        ctx.strokeStyle = strokeColor
        ctx.lineWidth = strokeW
        ctx.strokeRect(x, y, w, h)

        const shortName = String(entry.name || '').replace(/（.*?）|\(.*?\)/g, '').trim()
        const label = shortName ? `${entry.code} ${shortName}` : entry.code
        const padX = Math.max(6, Math.round(fontSize * 0.45))
        const padY = Math.max(3, Math.round(fontSize * 0.22))
        const tw = ctx.measureText(label).width
        const lh = fontSize + padY * 2
        const lw = tw + padX * 2
        const lx = Math.max(2, Math.min(x, cw - lw - 2))
        const ly = (y - lh - 2 >= 0) ? (y - lh - 2) : Math.min(y + 2, ch - lh - 2)

        ctx.fillStyle = strokeColor
        ctx.fillRect(lx, ly, lw, lh)
        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, lx + padX, ly + padY)
      }
    } else if (emptyLabel) {
      const msgSize = Math.max(13, Math.round(cw / 44))
      ctx.font = `500 ${msgSize}px "PingFang SC", "Microsoft YaHei UI", "Segoe UI", sans-serif`
      const padX = 10
      const padY = 6
      const tw = ctx.measureText(emptyLabel).width
      ctx.fillStyle = 'rgba(24, 24, 27, 0.78)'
      ctx.fillRect(12, 12, tw + padX * 2, msgSize + padY * 2)
      ctx.fillStyle = '#f4f4f5'
      ctx.fillText(emptyLabel, 12 + padX, 12 + padY)
    }
  }
  img.src = imgUrl
}

async function runBatchBusArbitration() {
  const events = data.map(r => ({
    file: r.file,
    agent1: r.agent1 || null,
    error: r.error || null,
    human_decision: humanDecisions[r.file] || null,
  }))
  const res = await fetch('/batch/arbitrate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Mine': '1' },
    body: JSON.stringify({
      batch_id: currentBatchId,
      day: currentDay,
      demo: false,
      events,
      staff: getCurrentStaffList(currentDay),
    }),
  })
  if (!res.ok) {
    throw new Error(await res.text())
  }
  batchResult = await res.json()
  completedTickets.clear()
  rebuildMergedGroupMap()

  const byFile = {}
  for (const inc of (batchResult.incidents || [])) {
    for (const fn of (inc.source_files || [])) {
      byFile[fn] = byFile[fn] || []
      byFile[fn].push(inc)
    }
  }
  for (const ref of cardRefs) {
    const r = ref.record
    const hitIncs = byFile[r.file] || []
    if (hitIncs.length) {
      r.bus_incident = hitIncs[0]
      r.agent2 = hitIncs.flatMap(x => x.role_assignments || [])
    } else {
      r.bus_incident = null
      r.agent2 = []
    }
    ref.flags = classifyRecord(r)
    updateQueueItem(ref)
  }

  updateBusStrip()
  applyFiltersAndSort()
  if (!userPinnedSelection) {
    const vis = getOrderedRefs(true)
    if (vis.length) selectRef(vis[0], false)
    else renderDetailPane()
  } else {
    renderDetailPane()
  }
  renderOverviewPanel()
  updateStatusSummary(activeBatchPrefix, activeBatchTotal, activeBatchFinishedLabel)
}

async function submitUncertainDecision(ref, riskCode, note) {
  const r = ref.record
  const res = await fetch('/arbitrate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Mine': '1' },
    body: JSON.stringify({
      file: r.file,
      day: r.day || currentDay,
      demo: !!r.demo,
      persist_order: false,
      action: 'override',
      ticket: '',
      risk_code: riskCode,
      note: note || '',
      staff: getCurrentStaffList(r.day || currentDay),
      busy_ids: [],
    }),
  })
  if (!res.ok) throw new Error(await res.text())
  const rec = await res.json()
  r.human_arbitration = {
    ...rec,
    status_label: riskCode ? '人工判定有问题 · 已进入总线派单' : '人工判定没问题',
  }
  humanDecisions[r.file] = { action: 'override', risk_code: riskCode, note: note || '' }
  await runBatchBusArbitration()

  const remaining = cardRefs.filter(x => x.flags.isPendingArb).length
  const actionMsg = riskCode ? `已判定 ${riskCode} 并更新派单` : '已归档为无隐患'
  showToast(remaining ? `${actionMsg}（剩余 ${remaining} 张待仲裁）` : `${actionMsg}（全部存疑已处理）`, 'ok', 2800)

  if (activeFilter === 'pending_arb') {
    const nextPending = findNextPendingArb(ref)
    if (nextPending) {
      userPinnedSelection = true
      selectRef(nextPending, true)
    }
  }
}

function renderDetailPane() {
  const pane = $('detail_pane')
  pane.replaceChildren()

  if (!selectedRef) {
    pane.append(make('div', searchQuery ? '无匹配的监控记录。' : '请在左侧事件清单中选择一条监控记录查看详情。', 'detail-empty'))
    return
  }

  const ref = selectedRef
  const r = ref.record
  const flags = ref.flags
  const arb = r.human_arbitration || null
  const isCleared = !!(arb && !arb.risk)
  const hasAiHit = !!(r.agent1 && Array.isArray(r.agent1.risks) && r.agent1.risks.length) || !!(r.agent2 && r.agent2.length)
  const showDual = hasAiHit || flags.canArbitrate
  const aiBoxes = collectAiBoxes(r)
  const eng = getEngineBadge(r)

  const nav = getSelectionNavState()
  const head = make('div', '', 'detail-head')
  const headLeft = make('div', '', 'detail-head-left')
  headLeft.append(
    make('span', r.file, 'detail-file'),
    make('span', eng.text, `engine-pill ${eng.cls}`),
    make('span', nav.posText, 'detail-pos mono'),
  )

  const headActions = make('div', '', 'detail-actions')
  const boxesBtn = Object.assign(make('button', showBoxes ? '隐藏框' : '显示框', `btn btn-sm${!showBoxes ? ' btn-active' : ''}`), {
    id: 'detail_boxes_btn',
    type: 'button',
    title: '快捷键 H',
  })
  boxesBtn.onclick = toggleBoxes

  const boostBtn = Object.assign(make('button', '提亮暗部', `btn btn-sm${detailBoost ? ' btn-active' : ''}`), {
    id: 'detail_boost_btn',
    type: 'button',
    title: '快捷键 B',
  })
  boostBtn.onclick = toggleBoost

  const prevBtn = make('button', '上一张', 'btn btn-sm')
  prevBtn.type = 'button'
  prevBtn.disabled = !nav.prevRef
  prevBtn.onclick = () => navigateSelection(-1)

  const nextBtn = make('button', nav.removedFromFilter ? '下一张待审' : '下一张', 'btn btn-sm')
  nextBtn.type = 'button'
  nextBtn.disabled = !nav.nextRef
  nextBtn.onclick = () => navigateSelection(1)

  const zoomBtn = make('button', '全屏大图', 'btn btn-sm')
  zoomBtn.type = 'button'
  zoomBtn.title = '快捷键 Z'
  zoomBtn.onclick = () => openZoomModal(ref)

  if (showDual) headActions.append(boxesBtn)
  headActions.append(boostBtn, prevBtn, nextBtn, zoomBtn)
  head.append(headLeft, headActions)
  pane.append(head)

  if (r.bus_incident && Array.isArray(r.bus_incident.source_files) && r.bus_incident.source_files.length > 1) {
    const grp = mergedGroupMap[r.bus_incident.incident_key || r.bus_incident.code]
    const strip = make('div', '', 'merged-file-strip')
    strip.append(make('span', grp ? `${grp.fullLabel}：` : `合并组（共 ${r.bus_incident.source_files.length} 张）：`))
    for (const fn of r.bus_incident.source_files) {
      const chip = make('button', fn, `merged-chip${fn === r.file ? ' active' : ''}`)
      chip.type = 'button'
      chip.onclick = () => {
        const target = cardRefs.find(x => x.record.file === fn)
        if (target) {
          userPinnedSelection = true
          selectRef(target, true)
        }
      }
      strip.append(chip)
    }
    pane.append(strip)
  }

  const compare = make('div', '', `detail-compare${showDual ? '' : ' single'}`)
  if (showDual) {
    const aiFig = make('figure', '', 'compare-box')
    const aiHead = make('div', '', 'compare-head')
    aiHead.append(
      make('span', 'AI 标注图'),
      make('span', `${eng.detail} · ${aiBoxes.length ? `${aiBoxes.length} 处框` : '无框'}`, 'compare-sub'),
    )
    const aiFrame = make('div', '', 'compare-frame')
    const aiCanvas = Object.assign(make('canvas', '', `compare-canvas${detailBoost ? ' boost' : ''}`), { id: 'detail_ai_canvas' })
    drawAnnotatedCanvas(
      aiCanvas,
      ref.thumbUrl,
      showBoxes ? aiBoxes : [],
      showBoxes ? (hasAiHit ? '无坐标框，请结合文字依据核验' : '未标记风险区域') : '',
    )
    aiFrame.append(aiCanvas)
    aiFig.append(aiHead, aiFrame)
    aiFig.onclick = () => openZoomModal(ref)
    compare.append(aiFig)
  }

  const origFig = make('figure', '', 'compare-box')
  const origHead = make('div', '', 'compare-head')
  origHead.append(
    make('span', showDual ? '原始事件图' : '监控图像'),
    make('span', `日期 ${r.day || currentDay} · 点击放大`, 'compare-sub'),
  )
  const origFrame = make('div', '', 'compare-frame')
  const origImg = Object.assign(make('img', '', `compare-img${detailBoost ? ' boost' : ''}`), {
    src: ref.thumbUrl,
    alt: r.file,
  })
  origFrame.append(origImg)
  origFig.append(origHead, origFrame)
  origFig.onclick = () => openZoomModal(ref)
  compare.append(origFig)
  pane.append(compare)

  const secOut = make('div', '', 'detail-section')
  secOut.append(make('h4', '识别与派单结果', 'detail-section-title'))
  buildOutcomeNodes(r, secOut)
  if (arb) {
    const notePart = arb.note ? ` · 说明：${arb.note}` : ''
    secOut.append(make('div', `${arb.status_label}${notePart}`, `arb-summary ${isCleared ? 'ok' : ''}`))
  }
  pane.append(secOut)

  if (flags.canArbitrate) {
    const secArb = make('div', '', 'detail-section')
    secArb.append(make('h4', '人工仲裁', 'detail-section-title'))

    const row = make('div', '', 'arb-row')
    const statusWrap = make('div', '', 'arb-status')
    if (arb) {
      statusWrap.append(make('span', arb.status_label, `level-tag ${isCleared ? 'ok' : 'info'}`))
      if (arb.timestamp) statusWrap.append(make('span', arb.timestamp.replace('T', ' '), 'mono'))
    } else {
      statusWrap.append(make('span', '存疑 · 待人工判定', 'level-tag mid'))
    }
    const rowActions = make('div', '', 'arb-actions')
    const nextPending = findNextPendingArb(ref)
    if (nextPending) {
      const rem = cardRefs.filter(x => x !== ref && x.flags.isPendingArb).length
      const nextPendBtn = make('button', `继续审下一张存疑（余 ${rem}）`, 'btn btn-sm')
      nextPendBtn.type = 'button'
      nextPendBtn.onclick = () => {
        userPinnedSelection = true
        selectRef(nextPending, true)
      }
      rowActions.append(nextPendBtn)
    }
    row.append(statusWrap, rowActions)
    secArb.append(row)

    const form = make('div', '', 'arb-form')
    const grid = make('div', '', 'arb-form-grid')
    const riskLabel = make('label', '风险项')
    const riskSelect = make('select', '')
    const riskCodes = Object.keys(risksMeta)
    for (const [code, info] of Object.entries(risksMeta)) {
      const lv = String(info.level || '').includes('高') ? '高风险' : '中风险'
      riskSelect.append(Object.assign(make('option', `${code} ${info.name}（${lv}）`), { value: code }))
    }
    const tentativeCode = r.agent1 && Array.isArray(r.agent1.risks) && r.agent1.risks[0] && r.agent1.risks[0].code
    riskSelect.value =
      (arb && arb.risk && arb.risk.code) ||
      (tentativeCode && risksMeta[tentativeCode] ? tentativeCode : '') ||
      (riskCodes[0] || '')
    riskLabel.append(riskSelect)

    const noteLabel = make('label', '说明（可选）')
    const noteInput = Object.assign(make('input', ''), {
      type: 'text',
      placeholder: '选填判定依据',
      value: (arb && arb.note) || '',
    })
    noteLabel.append(noteInput)
    grid.append(riskLabel, noteLabel)

    const specBox = make('div', '', 'risk-spec-box')
    renderRiskSpecBox(specBox, riskSelect.value)
    riskSelect.onchange = () => renderRiskSpecBox(specBox, riskSelect.value)

    const foot = make('div', '', 'arb-form-foot')
    const issueBtn = make('button', '有问题 · 自动派单', 'btn btn-primary btn-sm')
    issueBtn.type = 'button'
    const okBtn = make('button', '没问题（无隐患）', 'btn btn-sm')
    okBtn.type = 'button'
    const errMsg = make('span', '', 'arb-msg')

    const submitDecision = async (riskCode) => {
      errMsg.textContent = ''
      issueBtn.disabled = true
      okBtn.disabled = true
      try {
        await submitUncertainDecision(ref, riskCode, noteInput.value.trim())
      } catch (e) {
        errMsg.textContent = '提交失败：' + e.message
        issueBtn.disabled = false
        okBtn.disabled = false
      }
    }
    issueBtn.onclick = () => submitDecision(riskSelect.value)
    okBtn.onclick = () => submitDecision('')

    foot.append(issueBtn, okBtn, errMsg)
    form.append(grid, specBox, foot)
    secArb.append(form)
    pane.append(secArb)
  }

  const details = make('details', '', 'json-box')
  details.append(make('summary', '查看原始 JSON 数据'))
  const split = make('div', '', 'json-split')

  const p1 = make('div', '', 'json-pane')
  p1.append(
    make('div', 'Agent 1 · 视觉隐患分析员输出 JSON', 'json-pane-head'),
    make('pre', JSON.stringify(r.agent1, null, 2)),
  )

  const p2 = make('div', '', 'json-pane')
  const p2Head = make('div', '', 'json-pane-head')
  p2Head.append(make('span', 'Agent 2 · 值班调度员输出 JSON'))
  const copyBtn = make('button', '复制完整 JSON', 'btn btn-sm')
  copyBtn.type = 'button'
  copyBtn.onclick = async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(r, null, 2))
      copyBtn.textContent = '已复制'
      showToast('已复制完整 JSON 到剪贴板', 'ok', 1800)
      setTimeout(() => { copyBtn.textContent = '复制完整 JSON' }, 1400)
    } catch {
      copyBtn.textContent = '复制失败'
      showToast('剪贴板复制失败', 'err', 2200)
    }
  }
  p2Head.append(copyBtn)
  const agent2Payload = {
    agent2_raw_json: (r.bus_incident && r.bus_incident.agent2_raw) || null,
    action_plan: (r.bus_incident && r.bus_incident.action_plan) || '',
    validated_orders: (r.agent2 || []).map(o => ({
      ticket: o.ticket,
      code: o.code,
      role: o.role,
      person_id: o.person ? o.person.id : '',
      person_name: o.person ? o.person.name : '',
      duty_status: !!o.duty_status,
      dispatch_type: o.dispatch_type,
      is_emergency_fallback: !!o.is_emergency_fallback,
      queue_pos: o.queue_pos,
      notify_departments: o.notify_departments || [],
    })),
    human_arbitration: r.human_arbitration || null,
  }
  p2.append(p2Head, make('pre', JSON.stringify(agent2Payload, null, 2)))
  split.append(p1, p2)
  details.append(split)
  pane.append(details)
}

function renderOverviewPanel() {
  const banner = $('overview_dept_banner')
  const body = $('overview_body')
  banner.replaceChildren()
  body.replaceChildren()
  if (!batchResult) {
    $('ov_toolbar_meta').textContent = '点击左侧分组切换查看'
    body.append(make('div', '完成扫描并执行总线仲裁后，这里将按人员展示待办 Todo 与在岗情况。', 'detail-empty'))
    return
  }

  const ov = batchResult.staff_overview || { busy_staff: [], idle_staff: [], off_duty_staff: [] }
  const busy = ov.busy_staff || []
  const idle = ov.idle_staff || []
  const off = ov.off_duty_staff || []
  const depts = batchResult.dept_notifications || []

  const activeTodoTotal = busy.reduce(
    (sum, s) => sum + s.todos.filter(t => !(t.ticket && completedTickets.has(t.ticket))).length,
    0,
  )
  $('ov_num_busy').textContent = String(busy.length)
  $('ov_num_idle').textContent = String(idle.length)
  $('ov_num_off').textContent = String(off.length)
  $('ov_toolbar_meta').textContent = `点击左侧分组切换 · 在班 ${busy.length + idle.length} 人 / 休班 ${off.length} 人 · 待办 ${activeTodoTotal} 单`

  if (depts.length) {
    const box = make('div', '', 'dept-banner')
    box.append(make('div', `已触发上级部门升级通知（${depts.length} 个部门，因专责缺岗或满载）`, 'dept-banner-title'))
    for (const d of depts) {
      const row = make('div', '', 'dept-banner-item')
      row.append(
        make('strong', `${d.department}`),
        document.createTextNode(`：${d.reasons.join('；')}（涉及 ${d.files.length} 张图像）`),
      )
      box.append(row)
    }
    banner.append(box)
  } else {
    banner.append(
      make('div', '上级部门升级通知：未触发（仅在对应岗位全员休班缺岗或专责满载时，才会通知上级部门）', 'dept-banner-ok'),
    )
  }

  if (overviewTab === 'busy') {
    body.append(make('div', `执行中人员（${busy.length} 人 · ${activeTodoTotal} 项待办）`, 'ov-section-head'))
    if (!busy.length) {
      body.append(make('div', '当前暂无已派单的执行人员。', 'queue-empty'))
      return
    }
    const grid = make('div', '', 'staff-grid')
    for (const s of busy) {
      const card = make('div', '', 'staff-card')
      const head = make('div', '', 'staff-head')
      const left = make('div', '')
      left.append(
        make('div', `${s.name}（${s.id}）`, 'staff-name'),
        make('div', `${s.job} · ${s.dept} · 上级：${s.parent}`, 'staff-meta'),
      )
      const activeCount = s.todos.filter(t => !(t.ticket && completedTickets.has(t.ticket))).length
      head.append(
        left,
        make('span', activeCount > 0 ? `待办 ${activeCount} / ${s.todos.length}` : '全部已完成', `level-tag ${activeCount > 0 ? 'info' : 'ok'}`),
      )
      card.append(head)

      const list = make('div', '', 'todo-list')
      let activeRank = 0
      for (const t of s.todos) {
        const done = !!(t.ticket && completedTickets.has(t.ticket))
        if (!done) activeRank++
        const isHigh = String(t.level || '').includes('高')
        const item = make('div', '', `todo-item ${done ? 'is-done' : (isHigh ? 'is-high' : 'is-mid')}`)

        const top = make('div', '', 'todo-top')
        const posLabel = make('span', '', `level-tag ${done ? 'ok' : (activeRank === 1 ? 'info' : 'mid')}`)
        if (!done && activeRank === 1) posLabel.append(make('span', '', 'active-dot'))
        posLabel.append(document.createTextNode(done ? '已完成' : (activeRank === 1 ? '执行中 #1' : `排队中 #${activeRank}`)))
        top.append(
          posLabel,
          make('span', isHigh ? '高风险' : '中风险', `level-tag ${isHigh ? 'high' : 'mid'}`),
          make('span', `${t.code} ${t.name}`, 'todo-title-text'),
        )
        item.append(top)

        const grp = mergedGroupMap[t.incident_key || t.code] || null
        const notifyTxt = (t.notify_departments && t.notify_departments.length)
          ? ` · 通知 ${t.notify_departments.join('、')}`
          : ''
        if (grp) {
          top.append(make('span', grp.fullLabel, 'level-tag info'))
          item.append(make('div', `职责：${t.role} · ${t.dispatch_type}${notifyTxt}`, 'todo-sub'))
          const gDetails = make('details', '', 'todo-group-files')
          gDetails.append(make('summary', `组内图像（${grp.count} 张）`))
          const gList = make('div', '', 'todo-group-list')
          for (const fn of grp.files) {
            gList.append(make('span', fn, 'todo-file-chip mono'))
          }
          gDetails.append(gList)
          item.append(gDetails)
        } else {
          const singleFile = (t.source_files || [])[0] || ''
          const filePart = singleFile ? ` · ${singleFile}` : ''
          item.append(make('div', `职责：${t.role} · ${t.dispatch_type}${filePart}${notifyTxt}`, 'todo-sub'))
        }

        const actions = make('div', '', 'todo-actions')
        if (t.ticket) {
          const doneBtn = make('button', done ? '撤销完成' : '标记完成', 'btn btn-sm')
          doneBtn.type = 'button'
          doneBtn.onclick = () => {
            const isNowDone = !completedTickets.has(t.ticket)
            if (!isNowDone) {
              completedTickets.delete(t.ticket)
              showToast(`已撤销完成：${t.code} ${t.name}`, 'info', 2000)
            } else {
              completedTickets.add(t.ticket)
              const nextActive = s.todos.find(x => x.ticket && !completedTickets.has(x.ticket))
              if (nextActive) showToast(`已完成 ${t.code}，${nextActive.code} 已自动顺延为执行中 #1`, 'ok', 2800)
              else showToast(`${s.name} 的全部待办已完成`, 'ok', 2400)
            }
            fetch('/orders/' + encodeURIComponent(t.ticket), {
              method: 'PATCH',
              headers: { 'Content-Type': 'application/json', 'X-Mine': '1' },
              body: JSON.stringify({ completed: isNowDone }),
            }).catch(() => {})
            renderOverviewPanel()
            if (selectedRef) renderDetailPane()
            updateStatusSummary(activeBatchPrefix, activeBatchTotal, activeBatchFinishedLabel)
          }
          actions.append(doneBtn)
        }
        if (actions.childNodes.length) item.append(actions)
        list.append(item)
      }
      card.append(list)
      grid.append(card)
    }
    body.append(grid)
    return
  }

  if (overviewTab === 'idle') {
    body.append(make('div', `在班空闲人员（${idle.length} 人 · 可随时响应派单）`, 'ov-section-head'))
    if (!idle.length) {
      body.append(make('div', '今日在班人员均已分配待办。', 'queue-empty'))
      return
    }
    const grid = make('div', '', 'idle-grid')
    for (const p of idle) {
      const card = make('div', '', 'idle-card')
      card.append(
        make('div', `${p.name}（${p.id}）`, 'staff-name'),
        make('div', `${p.job} · ${p.dept}`, 'staff-meta'),
        make('div', `上级部门：${p.parent}`, 'staff-meta'),
        make('span', '在班空闲 · 待命', 'level-tag ok'),
      )
      grid.append(card)
    }
    body.append(grid)
    return
  }

  body.append(make('div', `今日休班人员（${off.length} 人）`, 'ov-section-head'))
  if (!off.length) {
    body.append(make('div', '今日无休班人员。', 'queue-empty'))
    return
  }
  const grid = make('div', '', 'idle-grid')
  for (const p of off) {
    const card = make('div', '', 'idle-card')
    card.append(
      make('div', `${p.name}（${p.id}）`, 'staff-name'),
      make('div', `${p.job} · ${p.dept}`, 'staff-meta'),
      make('div', `上级部门：${p.parent}`, 'staff-meta'),
      make('span', '今日休班', 'level-tag muted'),
    )
    grid.append(card)
  }
  body.append(grid)
}

function populateZoomModal(ref) {
  const r = ref.record
  const flags = ref.flags
  const hasAiHit = !!(r.agent1 && Array.isArray(r.agent1.risks) && r.agent1.risks.length) || !!(r.agent2 && r.agent2.length)
  const showDual = hasAiHit || flags.canArbitrate
  const aiBoxes = collectAiBoxes(r)
  const nav = getSelectionNavState()

  $('zoom_title').textContent = r.file
  $('zoom_pos').textContent = nav.posText
  $('zoom_prev').disabled = !nav.prevRef
  $('zoom_next').disabled = !nav.nextRef
  $('zoom_boxes').hidden = !showDual
  $('zoom_boxes').textContent = showBoxes ? '隐藏框' : '显示框'
  $('zoom_boxes').classList.toggle('btn-active', !showBoxes)
  $('zoom_boost').classList.toggle('btn-active', detailBoost)
  $('zoom_scale').textContent = zoomScale2x ? '适应窗口' : '1× 放大'
  $('zoom_scale').classList.toggle('btn-active', zoomScale2x)

  const body = $('zoom_body')
  body.replaceChildren()
  body.classList.toggle('single', !showDual)

  if (showDual) {
    const aiFig = make('figure', '', 'zoom-fig')
    aiFig.append(make('div', `AI 标注图 · ${aiBoxes.length ? `已标记 ${aiBoxes.length} 处区域` : '无定位框'}`, 'zoom-fig-head'))
    const aiFrame = make('div', '', `zoom-media-frame${zoomScale2x ? ' zoomed' : ''}`)
    aiFrame.onclick = toggleZoomScale
    const aiCanvas = Object.assign(make('canvas', '', `compare-canvas${detailBoost ? ' boost' : ''}`), { id: 'zoom_ai_canvas' })
    drawAnnotatedCanvas(
      aiCanvas,
      ref.thumbUrl,
      showBoxes ? aiBoxes : [],
      showBoxes ? (hasAiHit ? '无坐标框，请结合文字依据核验' : '未标记风险区域') : '',
    )
    aiFrame.append(aiCanvas)
    aiFig.append(aiFrame)
    body.append(aiFig)
  }

  const origFig = make('figure', '', 'zoom-fig')
  origFig.append(make('div', showDual ? '原始事件图（点击切换 1×/2×）' : '监控图像（点击切换 1×/2×）', 'zoom-fig-head'))
  const origFrame = make('div', '', `zoom-media-frame${zoomScale2x ? ' zoomed' : ''}`)
  origFrame.onclick = toggleZoomScale
  const origImg = Object.assign(make('img', '', `compare-img${detailBoost ? ' boost' : ''}`), {
    src: ref.thumbUrl,
    alt: r.file,
  })
  origFrame.append(origImg)
  origFig.append(origFrame)
  body.append(origFig)
}

function openZoomModal(ref) {
  zoomScale2x = false
  populateZoomModal(ref)
  $('zoom_modal').classList.add('open')
}

function closeZoomModal() {
  $('zoom_modal').classList.remove('open')
}

async function start() {
  const codes = selected()
  const day = $('day').value
  const files = selectedFiles.slice()
  const sheet = selectedCsvFile || $('sheet').files[0]

  document.querySelectorAll('.field.is-missing').forEach(el => el.classList.remove('is-missing'))
  const missing = []
  if (!files.length) { missing.push('监控图像'); $('img_dropzone').closest('.field')?.classList.add('is-missing') }
  if (!sheet) { missing.push('值班表 CSV'); $('csv_dropzone').closest('.field')?.classList.add('is-missing') }
  if (!day) { missing.push('值班日期'); $('day').closest('.field')?.classList.add('is-missing') }
  if (!codes.length) missing.push('至少一个风险项')
  if (missing.length) {
    showToast(`请先补充：${missing.join('、')}`, 'warn', 3500)
    return
  }

  currentDay = day
  currentBatchId = 'B' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6)
  stopRequested = false
  userPinnedSelection = false
  selectedRef = null
  batchResult = null
  mergedGroupMap = {}
  completedTickets = new Set()
  humanDecisions = {}
  searchQuery = ''
  $('queue_search').value = ''
  $('queue_search_clear').hidden = true
  activeBatchPrefix = MODE_LABELS[selectedYoloMode] || '在线分析'
  activeBatchTotal = files.length
  activeBatchFinishedLabel = '扫描中'

  document.body.classList.add('has-results')
  updateConfigSummary(files.length, day, codes.length)
  setConfigCollapsed(true)

  $('run').disabled = true
  $('stop').style.display = 'inline-block'
  $('stop').disabled = false
  $('stop_collapsed').style.display = 'inline-block'
  $('stop_collapsed').disabled = false
  $('status_bar').style.display = 'block'
  $('bus_strip').style.display = 'none'
  $('status_nav_row').style.display = 'flex'
  $('progress_track').style.display = 'block'
  $('progress_fill').style.width = '0%'
  $('export_group').style.display = 'flex'
  $('kpi_chips').replaceChildren()
  setActiveView('events')

  data = []
  cardRefs = []
  urls.forEach(u => URL.revokeObjectURL(u))
  urls = []
  $('results').replaceChildren()
  renderDetailPane()
  activeFilter = 'all'
  document.querySelectorAll('#filter_tabs .filter-btn').forEach(b => b.classList.toggle('active', b.dataset.filter === 'all'))
  applyFiltersAndSort()

  try {
    for (const file of files) {
      if (stopRequested) break
      const name = file.webkitRelativePath || file.name
      $('status_text').textContent = `${activeBatchPrefix}（1/2 视觉扫描）：${data.length + 1} / ${files.length}（${name}）`
      const fd = new FormData()
      fd.append('day', day)
      fd.append('csv', sheet)
      fd.append('image', file, name)
      fd.append('mode', 'live')
      fd.append('yolo_mode', selectedYoloMode)
      fd.append('enhance', '1')
      fd.append('use_cache', '1')
      fd.append('skip_dispatch', '1')
      codes.forEach(c => fd.append('code', c))

      abortController = new AbortController()
      let r
      try {
        const res = await fetch('/scan', {
          method: 'POST',
          headers: { 'X-Mine': '1' },
          body: fd,
          signal: abortController.signal,
        })
        r = res.ok ? await res.json() : { file: name, error: await res.text() }
      } catch (e) {
        if (e.name === 'AbortError' && stopRequested) break
        r = { file: name, error: String(e) }
      }
      data.push(r)
      const ref = renderQueueItem(r, file, data.length - 1)
      $('progress_fill').style.width = `${Math.round((data.length / files.length) * 100)}%`
      applyFiltersAndSort()
      if (!selectedRef) selectRef(ref, false)
    }

    if (data.length) {
      $('status_text').textContent = `${activeBatchPrefix}（2/2 总线仲裁与多职责派单中…）`
      activeBatchFinishedLabel = stopRequested ? '已停止' : '完成'
      await runBatchBusArbitration()
      showToast(stopRequested ? `已停止扫描（已完成 ${data.length} 张）` : `分析完成：共 ${data.length} 张图像已进入复核`, stopRequested ? 'warn' : 'ok', 2800)
    } else {
      activeBatchFinishedLabel = '已停止'
      updateStatusSummary(activeBatchPrefix, files.length, activeBatchFinishedLabel)
    }
  } catch (e) {
    $('status_text').textContent = `总线仲裁失败：${String(e)}`
    showToast('总线仲裁失败：' + String(e), 'err', 4000)
  } finally {
    abortController = null
    $('progress_track').style.display = 'none'
    $('stop').style.display = 'none'
    $('stop').disabled = true
    $('stop_collapsed').style.display = 'none'
    $('stop_collapsed').disabled = true
    $('run').disabled = false
  }
}

async function openHistory() {
  $('history_modal').classList.add('open')
  const body = $('history_body')
  body.textContent = '正在加载历史工单…'
  try {
    const rows = await (await fetch('/orders')).json()
    if (!rows.length) {
      body.textContent = '暂无已归档的在线工单。'
      return
    }
    const table = make('table', '', 'history-table')
    const thead = make('thead', '')
    const hr = make('tr', '')
    for (const h of ['工单号', '日期', '关联文件', '风险项', '负责职责', '派遣人员', '今日值班', '状态', '派单状态 / 部门通知']) {
      hr.append(make('th', h))
    }
    thead.append(hr)
    const tbody = make('tbody', '')
    for (const item of rows) {
      const o = item.order || {}
      const r = o.risk || {}
      const p = o.person || {}
      const tr = make('tr', '')
      const notify = (o.notify_departments || []).join('、')
      tr.append(
        make('td', o.ticket || '', 'mono'),
        make('td', item.day || '', 'mono'),
        make('td', item.file || '', 'mono'),
        make('td', `${r.code || ''} ${r.name || ''}`),
        make('td', o.role || '—'),
        make('td', p.name ? `${p.name}（${p.id}）` : '待人工处理'),
        make('td', o.duty_status ? '是' : '否'),
        make('td', o.completed ? '已完成' : '待处理'),
        make('td', `${o.dispatch_type || (o.is_emergency_fallback ? '应急兜底' : '专责派单')}${notify ? ' · 通知 ' + notify : ''}`),
      )
      tbody.append(tr)
    }
    table.append(thead, tbody)
    body.replaceChildren(table)
  } catch (e) {
    body.textContent = '加载失败：' + String(e)
  }
}

function download(name, text) {
  const a = make('a', '')
  const blobUrl = URL.createObjectURL(new Blob([text]))
  a.href = blobUrl
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(blobUrl), 1500)
}

$('save').onclick = () => {
  download('总线仲裁与派单结果.json', JSON.stringify({ batch: batchResult, items: data }, null, 2))
  showToast('已导出 JSON 结果文件', 'ok', 2000)
}
$('table').onclick = () => {
  const rows = [['工单号', '风险编码', '风险等级', '风险名称', '负责职责', '派遣姓名', '员工编号', '今日是否值班', '派单类型', '排队位次', '是否完成', '通知上级部门', '关联图像数', '关联图像', '现场处置建议', '依据说明']]
  if (batchResult && batchResult.incidents) {
    for (const inc of batchResult.incidents) {
      for (const a of (inc.role_assignments || [])) {
        const p = a.person || {}
        const done = a.ticket && completedTickets.has(a.ticket) ? '是' : '否'
        rows.push([
          a.ticket || '', inc.code, inc.level, inc.name, a.role || '',
          p.name || '', p.id || '', a.duty_status ? '是' : '否', a.dispatch_type || '',
          a.queue_pos || '', done, (a.notify_departments || []).join('、'),
          (inc.source_files || []).length, (inc.source_files || []).join('、'),
          inc.action_plan || a.action_plan || '', a.reason || '',
        ])
      }
    }
  }
  download('派单工单.csv', '\ufeff' + rows.map(row =>
    row.map(v => '"' + String(v ?? '').replace(/^([\s=+@-])/, "'$1").replaceAll('"', '""') + '"').join(',')
  ).join('\r\n'))
  showToast('已导出 CSV 派单工单表', 'ok', 2000)
}

init()
