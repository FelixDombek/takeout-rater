<script lang="ts">
  import Combobox, { type ComboBoxOption } from '#lib/components/shared-components/Combobox.svelte';
  import SearchCameraSection from '#lib/components/shared-components/search-bar/SearchCameraSection.svelte';
  import SearchDateSection from '#lib/components/shared-components/search-bar/SearchDateSection.svelte';
  import SearchDisplaySection from '#lib/components/shared-components/search-bar/SearchDisplaySection.svelte';
  import SearchLocationSection from '#lib/components/shared-components/search-bar/SearchLocationSection.svelte';
  import SearchMediaSection from '#lib/components/shared-components/search-bar/SearchMediaSection.svelte';
  import SearchPeopleSection from '#lib/components/shared-components/search-bar/SearchPeopleSection.svelte';
  import SearchRatingsSection from '#lib/components/shared-components/search-bar/SearchRatingsSection.svelte';
  import SearchTagsSection from '#lib/components/shared-components/search-bar/SearchTagsSection.svelte';
  import {
    getSearchDatePreset,
    getSearchDateTitle,
    getSearchMediaTitle,
    getSearchPlacesTitle,
  } from '#lib/components/shared-components/search-bar/search-bar-utils.ts';
  import { authManager } from '#lib/managers/auth-manager.svelte.ts';
  import { searchManager } from '#lib/managers/search-manager.svelte.ts';
  import FilterSection from '#lib/rater/FilterSection.svelte';
  import type { RaterMetric } from '#lib/rater/api.ts';
  import { MAX_ORDERS, MAX_RANGES, bestFirst, emptyForm, type RatingsForm } from '#lib/rater/search.ts';
  import { AssetOrder, type AlbumResponseDto } from '@immich/sdk';
  import { Button, IconButton, Input, NumberInput, Text } from '@immich/ui';
  import {
    mdiAccount,
    mdiCalendarBlank,
    mdiCamera,
    mdiClose,
    mdiFileOutline,
    mdiImage,
    mdiImageAlbum,
    mdiMapMarker,
    mdiPlus,
    mdiSwapVertical,
    mdiTagMultiple,
    mdiTune,
  } from '@mdi/js';
  import { t } from 'svelte-i18n';

  type Props = {
    metrics: RaterMetric[];
    albums: AlbumResponseDto[];
    form: RatingsForm;
  };

  let { metrics, albums, form = $bindable() }: Props = $props();

  const metricByKey = $derived(new Map(metrics.map((metric) => [metric.key, metric])));
  const metricOptions = $derived(metrics.map(({ key, name }) => ({ id: key, label: name, value: key })));
  const albumOptions = $derived(
    albums.map(({ id, albumName }) => ({ id, label: albumName || $t('unnamed_album'), value: id })),
  );

  const search = $derived(searchManager.filter);
  let peopleTitle = $state<string>();
  let tagsTitle = $state<string>();

  const selected = (options: ComboBoxOption[], value: string | undefined) =>
    options.find((option) => option.value === value);

  const displayTitle = $derived(
    [
      search.display.isFavorite && $t('favorites'),
      search.display.isArchive && $t('archive'),
      search.display.isNotInAlbum && $t('not_in_any_album'),
      search.rating && '★'.repeat(search.rating),
    ]
      .filter(Boolean)
      .join(', '),
  );

  const clear = () => {
    searchManager.reset();
    peopleTitle = tagsTitle = undefined;
    form = emptyForm(metrics);
  };
</script>

<div class="flex flex-col gap-2">
  <Text fontWeight="medium">Scores</Text>
  {#each form.ranges as range, index (range)}
    {const metric = $derived(range.metric === undefined ? undefined : metricByKey.get(range.metric))}
    <div class="rounded-xl bg-light-100 p-3 dark:bg-dark-700" data-testid="rater-range">
      <div class="flex items-center gap-1">
        <div class="min-w-0 flex-1">
          <Combobox
            label="Score to filter by"
            hideLabel
            defaultFirstOption
            options={metricOptions}
            selectedOption={selected(metricOptions, range.metric)}
            placeholder="Choose a score"
            onSelect={(option) => {
              range.metric = option?.value;
              range.gte = range.lte = undefined;
            }}
          />
        </div>
        <IconButton
          size="small"
          shape="round"
          color="secondary"
          variant="ghost"
          icon={mdiClose}
          aria-label="Remove score filter"
          onclick={() => form.ranges.splice(index, 1)}
        />
      </div>
      {#if metric}
        <div class="mt-2 flex items-center gap-2 text-sm">
          <NumberInput
            size="small"
            step="any"
            placeholder={String(metric.min)}
            aria-label="Lowest {metric.name}"
            bind:value={range.gte}
          />
          <span>to</span>
          <NumberInput
            size="small"
            step="any"
            placeholder={String(metric.max)}
            aria-label="Highest {metric.name}"
            bind:value={range.lte}
          />
        </div>
        {#if metric.description}
          <p class="mt-2 text-xs text-gray-500 dark:text-gray-400">{metric.description}</p>
        {/if}
      {/if}
    </div>
  {/each}
  {#if form.ranges.length < MAX_RANGES}
    <div>
      <Button size="small" variant="ghost" leadingIcon={mdiPlus} onclick={() => void form.ranges.push({})}
        >Add score filter</Button
      >
    </div>
  {/if}

  <Text class="mt-2" fontWeight="medium">Sort by</Text>
  {#each form.orders as order, index (order)}
    <div class="rounded-xl bg-light-100 p-3 dark:bg-dark-700" data-testid="rater-order">
      <div class="flex items-center gap-1">
        <div class="min-w-0 flex-1">
          <Combobox
            label="Score to sort by"
            hideLabel
            defaultFirstOption
            options={metricOptions}
            selectedOption={selected(metricOptions, order.metric)}
            placeholder="Choose a score"
            onSelect={(option) => {
              order.metric = option?.value;
              order.direction = bestFirst(option && metricByKey.get(option.value));
            }}
          />
        </div>
        <IconButton
          size="small"
          shape="round"
          color="secondary"
          variant="ghost"
          icon={mdiClose}
          aria-label="Remove sort level"
          onclick={() => form.orders.splice(index, 1)}
        />
      </div>
      {#if order.metric}
        <Button
          size="small"
          variant="ghost"
          color="secondary"
          class="mt-1"
          leadingIcon={mdiSwapVertical}
          title="Reverse the order"
          onclick={() => (order.direction = order.direction === AssetOrder.Desc ? AssetOrder.Asc : AssetOrder.Desc)}
          >{order.direction === AssetOrder.Desc ? 'Highest first' : 'Lowest first'}</Button
        >
      {/if}
    </div>
  {:else}
    <Text size="small" color="muted">Newest first</Text>
  {/each}
  {#if form.orders.length < MAX_ORDERS}
    <div class="pb-3">
      <Button
        size="small"
        variant="ghost"
        leadingIcon={mdiPlus}
        onclick={() => void form.orders.push({ direction: AssetOrder.Desc })}
        >{form.orders.length > 0 ? 'Then sort by' : 'Sort by a score'}</Button
      >
    </div>
  {/if}
</div>

<FilterSection title={$t('people')} icon={mdiAccount} summary={peopleTitle}>
  <SearchPeopleSection bind:title={peopleTitle} parentPromise={undefined} />
</FilterSection>
<FilterSection
  title={$t('places')}
  icon={mdiMapMarker}
  summary={getSearchPlacesTitle(search.location.city, search.location.state, search.location.country)}
>
  <SearchLocationSection />
</FilterSection>
<FilterSection
  title={$t('date')}
  icon={mdiCalendarBlank}
  summary={getSearchDateTitle(
    getSearchDatePreset(search.date.takenAfter, search.date.takenBefore),
    search.date.takenAfter,
    search.date.takenBefore,
  )}
>
  <SearchDateSection />
</FilterSection>
<FilterSection title={$t('album')} icon={mdiImageAlbum} summary={selected(albumOptions, form.albumId)?.label}>
  <Combobox
    label={$t('album')}
    hideLabel
    defaultFirstOption
    options={albumOptions}
    selectedOption={selected(albumOptions, form.albumId)}
    placeholder={$t('search_albums')}
    onSelect={(option) => (form.albumId = option?.value)}
  />
</FilterSection>
{#if authManager.authenticated && authManager.preferences.tags.enabled}
  <FilterSection title={$t('tags')} icon={mdiTagMultiple} summary={tagsTitle}>
    <SearchTagsSection bind:title={tagsTitle} parentPromise={undefined} />
  </FilterSection>
{/if}
<FilterSection title={$t('media')} icon={mdiImage} summary={getSearchMediaTitle(search.mediaType)}>
  <SearchMediaSection />
</FilterSection>
<FilterSection
  title={$t('camera')}
  icon={mdiCamera}
  summary={[search.camera.make, search.camera.model].filter(Boolean).join(' ')}
>
  <SearchCameraSection />
</FilterSection>
<FilterSection title={$t('file_name_text')} icon={mdiFileOutline} summary={form.fileName}>
  <Input bind:value={form.fileName} aria-label={$t('file_name_text')} placeholder="Part of the file name" />
</FilterSection>
<FilterSection title={$t('display_options')} icon={mdiTune} summary={displayTitle}>
  <SearchDisplaySection />
  {#if authManager.authenticated && authManager.preferences.ratings.enabled}
    <SearchRatingsSection />
  {/if}
</FilterSection>

<div class="border-t border-light-200 pt-3 dark:border-dark-600">
  <Button size="small" shape="round" variant="outline" color="secondary" onclick={clear}>{$t('clear_all')}</Button>
</div>
