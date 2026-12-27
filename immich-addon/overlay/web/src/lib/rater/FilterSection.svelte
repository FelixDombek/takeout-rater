<script lang="ts">
  import { Icon } from '@immich/ui';
  import { mdiChevronDown, mdiChevronUp } from '@mdi/js';
  import type { Snippet } from 'svelte';

  type Props = {
    title: string;
    icon: string;
    /** What is currently filtered, shown while the section is closed. */
    summary?: string;
    children: Snippet;
  };

  let { title, icon, summary = '', children }: Props = $props();

  let isOpen = $state(false);
  const id = $props.id();
</script>

<section class="border-t border-light-200 dark:border-dark-600">
  <button
    type="button"
    class="flex w-full items-center gap-3 py-3 text-start text-sm font-medium"
    aria-expanded={isOpen}
    aria-controls={id}
    onclick={() => (isOpen = !isOpen)}
  >
    <Icon {icon} size="20" />
    <span>{title}</span>
    <span class="min-w-0 flex-1 truncate text-end font-normal text-primary">{isOpen ? '' : summary}</span>
    <Icon icon={isOpen ? mdiChevronUp : mdiChevronDown} size="20" />
  </button>
  <div {id} class={isOpen ? 'pb-5' : undefined}>
    {#if isOpen}
      {@render children()}
    {/if}
  </div>
</section>
