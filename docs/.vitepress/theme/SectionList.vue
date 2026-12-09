<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { data as notes } from '../notes.data'

const props = defineProps<{
  section: string
}>()

const items = computed(() => notes.bySection[props.section] || [])
</script>

<template>
  <div class="section-auto-list">
    <ul v-if="items.length" class="section-ul">
      <li v-for="item in items" :key="item.url" class="section-li">
        <div class="section-li-top">
          <a :href="withBase(item.url)">{{ item.title }}</a>
          <time :datetime="item.date">{{ item.date }}</time>
        </div>
        <p v-if="item.description" class="section-li-desc">{{ item.description }}</p>
      </li>
    </ul>
    <p v-else class="section-empty">
      本目录暂无已发布笔记。将新的 <code>.md</code> 文件放入 <code>docs/{{ section }}/</code> 后推送，即可自动出现在此处与首页。
    </p>
  </div>
</template>
