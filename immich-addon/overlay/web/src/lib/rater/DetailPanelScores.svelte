<script lang="ts">
  import { authManager } from '#lib/managers/auth-manager.svelte.ts';
  import { getAssetScores, type RaterAssetScore } from '#lib/rater/api.ts';
  import { formatScore } from '#lib/rater/search.ts';
  import { Icon, Text } from '@immich/ui';
  import { mdiChevronDown, mdiChevronUp } from '@mdi/js';

  type Props = {
    assetId: string;
    isOwner: boolean;
  };

  let { assetId, isOwner }: Props = $props();

  const STORAGE_KEY = 'rater-scores-closed';

  let scores = $state<RaterAssetScore[]>([]);
  let isOpen = $state(localStorage.getItem(STORAGE_KEY) !== 'true');

  const isVisible = $derived(isOwner && authManager.authenticated && !authManager.isSharedLink);

  $effect(() => {
    scores = [];
    if (!isVisible) {
      return;
    }
    const controller = new AbortController();
    getAssetScores(assetId, controller.signal)
      .then((result) => (scores = result))
      .catch((error) => {
        // the panel is still useful without scores
        if (!controller.signal.aborted) {
          console.error('Could not load the scores', error);
        }
      });
    return () => controller.abort();
  });

  const toggle = () => {
    isOpen = !isOpen;
    localStorage.setItem(STORAGE_KEY, String(!isOpen));
  };

  const percent = ({ value, min, max }: RaterAssetScore) =>
    max === min ? 0 : Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100));
</script>

{#if scores.length > 0}
  <section class="px-4 pt-4" data-testid="rater-scores">
    <button type="button" class="flex h-10 w-full items-center justify-between" aria-expanded={isOpen} onclick={toggle}>
      <Text size="small" color="muted">Scores</Text>
      <Icon icon={isOpen ? mdiChevronUp : mdiChevronDown} size="20" />
    </button>
    {#if isOpen}
      <ul class="flex flex-col gap-2 text-sm">
        {#each scores as score (score.key)}
          <li title={score.description}>
            <div class="flex justify-between gap-3">
              <span class="min-w-0">{score.name}</span>
              <span class="tabular-nums">{formatScore(score.value, score)}</span>
            </div>
            <div class="mt-1 h-1 rounded-full bg-light-200 dark:bg-dark-600">
              <div class="h-1 rounded-full bg-primary" style:width="{percent(score)}%"></div>
            </div>
          </li>
        {/each}
      </ul>
    {/if}
  </section>
{/if}
